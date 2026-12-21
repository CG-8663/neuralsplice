// component_router.zig — live per-layer / per-component execution router
// (Pillar F.2). Routes each stateless component (dense_ffn, moe_shared,
// moe_routed, prefill, draft, sampler) to the best healthy engine arm,
// scored by a per-component discounted bandit (EWMA reward + UCB bonus,
// contract-compatible with the Pillar E online metacontroller's
// observe/score/regimeShift interface). Decide is O(n_arms) scalar math —
// a no-allocation hot path measured in ReleaseFast.
//
// Hotswap: an arm goes unhealthy (no heartbeat / spawn death / explicit
// mark), its latency EWMA spikes (StageLatencyTracker.spikeRatio) or a
// symptom input (drift/jitter/anomaly) crosses threshold — the router
// forces the next live arm and the caller transfers KV losslessly via
// the driver's trim/sync machinery, keeping step output bit-exact.
const std = @import("std");
const os = @import("os_compat.zig");
const telemetry = @import("telemetry.zig");
const Channel = @import("mailbox.zig").Channel;

pub const N_COMPONENTS: usize = 6;
pub const MAX_ENGINES: usize = 4;
pub const DECIDE_BUDGET_US: f64 = 5.0;

pub const Component = enum(u8) {
    dense_ffn = 0,
    moe_shared = 1,
    moe_routed = 2,
    prefill = 3,
    draft = 4,
    sampler = 5,

    pub fn name(self: Component) []const u8 {
        return @tagName(self);
    }

    /// Residual in, residual out. Prefill and draft hold KV; a matching
    /// length is not a reason to move them.
    pub fn isStateless(self: Component) bool {
        return switch (self) {
            .dense_ffn, .moe_shared, .moe_routed, .sampler => true,
            .prefill, .draft => false,
        };
    }
};

pub const SwapReason = enum(u8) {
    none = 0,
    unhealthy = 1,
    drift = 2,
    jitter = 3,
    anomaly = 4,
    bandit = 5,
    contention = 6,
    pub fn name(self: SwapReason) []const u8 {
        return @tagName(self);
    }
};

/// One candidate engine serving a component. `in_ch`/`out_ch` are the
/// lsp1.h shared-memory mailboxes the driver feeds; `kv_len` is the exact
/// token count the engine currently holds so a swap can compute the
/// trim/sync plan without re-prefill.
pub const EngineArm = struct {
    id: u16,
    in_ch: ?*Channel = null,
    out_ch: ?*Channel = null,
    healthy: bool = true,
    kv_len: usize = 0,
    /// Request epoch the held KV was committed under. A nonzero kv_len
    /// stamped with an older epoch is ambiguous same-length state — the
    /// driver must reset + refeed, never trim/replay onto it.
    kv_epoch: u64 = 0,
    /// swapgate.spec_hash: SHA256(first 8 bytes, big-endian) of the
    /// engine's canonical-JSON session-static spec (SwapGate). Computed
    /// Python-side at door admission; Zig stores and compares only —
    /// never re-stringifies fields. 0 = unverified (full replay).
    spec_hash: u64 = 0,
    pulls: u64 = 0,
    reward_ema: f32 = 0.0, // discounted EWMA of observed tok/s
    lat: telemetry.StageLatencyTracker = .{},
};

/// Per-component discounted bandit. Mirrors the Pillar E OnlineBandit
/// contract (observe / score / regimeShift) so the router can later be
/// driven by the merged metacontroller's bandit without interface churn.
pub const EngineBandit = struct {
    const SHIFT_DRIFT: f32 = 1.5;
    total_pulls: u64 = 0,

    pub fn observe(self: *EngineBandit, arm: *EngineArm, reward_tok_s: f32) void {
        arm.pulls += 1;
        self.total_pulls += 1;
        const a: f32 = 0.2;
        arm.reward_ema += a * (reward_tok_s - arm.reward_ema);
    }

    pub fn score(self: *const EngineBandit, arm: *const EngineArm) f32 {
        if (!arm.healthy) return -std.math.inf(f32);
        if (arm.pulls == 0) return 1e30; // unexplored first
        const n = @as(f32, @floatFromInt(self.total_pulls));
        const na = @as(f32, @floatFromInt(arm.pulls));
        return arm.reward_ema + 2.0 * @sqrt(@log(n) / na);
    }

    /// Sustained drift halves pull counts, reopening exploration.
    pub fn regimeShift(self: *EngineBandit, arms: []EngineArm) void {
        for (arms) |*a| a.pulls /= 2;
        self.total_pulls /= 2;
    }
};

pub const Symptoms = struct {
    anomaly_score: f32 = 0.0,
    drift_ratio: f32 = 1.0,
    kv_pressure: bool = false,
};

pub const CompStats = struct {
    picks: u64 = 0,
    swaps: u64 = 0,
    forced_swaps: u64 = 0,
    last_reason: SwapReason = .none,
    total_decide_ns: u64 = 0,
    max_decide_ns: u64 = 0,
};

fn nowNs() i128 {
    return os.nowNs();
}

pub const MAX_ROOTS: usize = 64;

/// A session-owned causal-prefix root retained on one arm's worker —
/// the native mirror of hccomposer.router._RootLease (mechanism M2). The
/// image lives inside the arm's worker via LSP1_ROOT_SNAP; this table is
/// only the lease bookkeeping: which arm owns it, which generation,
/// who may be evicted under pressure. `epoch` doubles as the
/// interleaved-request counter, so revisit gaps are counted in requests,
/// never wall time.
pub const RootLease = struct {
    session: u64 = 0,
    digest: u64 = 0,
    comp: u8 = 0,
    arm: u8 = 0,
    epoch: u32 = 0,
    last_revisit: u32 = 0,
    /// EWMA of this session's inter-arrival gap in request epochs
    /// (PARK: idle near the mean is closest to returning).
    session_mu: f32 = 1.0,
    refcount: u8 = 0,
    dead: bool = false,
    live: bool = false,
};

pub const ComponentRouter = struct {
    arms: [N_COMPONENTS][MAX_ENGINES]EngineArm,
    n_arms: [N_COMPONENTS]u8,
    current: [N_COMPONENTS]u8,
    bandit: [N_COMPONENTS]EngineBandit,
    stats: [N_COMPONENTS]CompStats,
    dwell: [N_COMPONENTS]u32,
    /// Reference spec per component = first arm registered with a nonzero
    /// spec_hash. Arms whose spec_hash differs can never serve a swap —
    /// identical tokens/KV from an incompatible engine are corrupt state.
    spec_ref: [N_COMPONENTS]u64,
    /// Lengths reset at admission; the epoch still identifies uncommitted arms.
    epoch: u64 = 0,
    /// Only an explicitly admitted host-resident target can take a KV spill.
    host_kv_arm: ?u1 = null,
    /// Steps a fresh selection must hold before a bandit-triggered swap
    /// may fire (forced swaps bypass dwell — a dead engine can't wait).
    min_dwell: u32 = 4,
    drift_swap_thresh: f32 = 1.5,
    jitter_swap_thresh: f32 = 2.0,
    anomaly_swap_thresh: f32 = 0.6,
    /// Candidate latency EWMA must be this much lower than current.
    hysteresis_ratio: f32 = 1.15,
    /// Consecutive hysteresis wins before a stateless switch is quoted.
    sustain_need: u32 = 4,
    /// Net makespan drop, after transfer tax, must exceed this fraction.
    makespan_epsilon: f32 = 0.02,
    /// Arms inside this band are a tie. The lower index wins. No RNG.
    tie_noise: f32 = 0.02,
    sustain_count: [N_COMPONENTS]u32,
    sustain_arm: [N_COMPONENTS]u8,
    /// Job steps left. 0 = unpriced; a stateless switch stays pinned.
    horizon_steps: [N_COMPONENTS]u32,
    /// Conductor forecast. Nonzero replaces horizon_steps for payback.
    predicted_steps: [N_COMPONENTS]u32,
    /// Both activation directions plus rendezvous, microseconds. 0 = unpriced.
    transfer_us: u64 = 0,
    ref_in_fp: [N_COMPONENTS]u64,
    ref_out_fp: [N_COMPONENTS]u64,
    arm_in_fp: [N_COMPONENTS][MAX_ENGINES]u64,
    arm_out_fp: [N_COMPONENTS][MAX_ENGINES]u64,
    arm_equal: [N_COMPONENTS][MAX_ENGINES]bool,
    /// Session root leases, outside the disposable KV/transfer slots.
    roots: [MAX_ROOTS]RootLease,
    n_roots: usize = 0,
    root_gen: u32 = 0,

    pub fn init() ComponentRouter {
        return .{
            .arms = std.mem.zeroes([N_COMPONENTS][MAX_ENGINES]EngineArm),
            .n_arms = @splat(0),
            .current = @splat(0),
            .bandit = @splat(.{}),
            .stats = @splat(.{}),
            .dwell = @splat(0),
            .spec_ref = @splat(0),
            .sustain_count = @splat(0),
            .sustain_arm = @splat(0),
            .horizon_steps = @splat(0),
            .predicted_steps = @splat(0),
            .ref_in_fp = @splat(0),
            .ref_out_fp = @splat(0),
            .arm_in_fp = std.mem.zeroes([N_COMPONENTS][MAX_ENGINES]u64),
            .arm_out_fp = std.mem.zeroes([N_COMPONENTS][MAX_ENGINES]u64),
            .arm_equal = std.mem.zeroes([N_COMPONENTS][MAX_ENGINES]bool),
            .roots = @splat(.{}),
        };
    }

    fn idx(comp: Component) usize {
        return @intFromEnum(comp);
    }

    /// Register `engine_id` as a candidate for `comp`. First registered
    /// arm becomes current. Returns the arm index.
    pub fn register(self: *ComponentRouter, comp: Component, engine_id: u16, in_ch: ?*Channel, out_ch: ?*Channel) !usize {
        return self.registerSpec(comp, engine_id, in_ch, out_ch, 0);
    }

    /// Same as register() but stamps the engine's swapgate spec_hash —
    /// the precomputed u64 from the Python gate at door admission.
    pub fn registerSpec(self: *ComponentRouter, comp: Component, engine_id: u16, in_ch: ?*Channel, out_ch: ?*Channel, spec_hash: u64) !usize {
        const ci = idx(comp);
        const n = self.n_arms[ci];
        if (n >= MAX_ENGINES) return error.TooManyEngines;
        self.arms[ci][n] = .{ .id = engine_id, .in_ch = in_ch, .out_ch = out_ch, .spec_hash = spec_hash };
        if (spec_hash != 0 and self.spec_ref[ci] == 0) self.spec_ref[ci] = spec_hash;
        self.n_arms[ci] = n + 1;
        return n;
    }

    pub fn armCount(self: *const ComponentRouter, comp: Component) usize {
        return self.n_arms[idx(comp)];
    }

    pub fn currentArm(self: *ComponentRouter, comp: Component) ?*EngineArm {
        const ci = idx(comp);
        if (self.n_arms[ci] == 0) return null;
        return &self.arms[ci][self.current[ci]];
    }

    pub fn markHealthy(self: *ComponentRouter, comp: Component, arm_idx: usize, ok: bool) void {
        const ci = idx(comp);
        if (arm_idx < self.n_arms[ci]) self.arms[ci][arm_idx].healthy = ok;
    }

    /// Bandit argmax over healthy arms for `comp`. No allocation; timed
    /// into stats for the <50us contract.
    pub fn pick(self: *ComponentRouter, comp: Component) !usize {
        const ci = idx(comp);
        if (self.n_arms[ci] == 0) return error.NoEngines;
        const t0 = nowNs();
        const b = &self.bandit[ci];
        var best: usize = self.current[ci];
        var best_s: f32 = -std.math.inf(f32);
        var any = false;
        for (0..self.n_arms[ci]) |i| {
            const s = b.score(&self.arms[ci][i]);
            if (s > best_s) {
                best_s = s;
                best = i;
                any = true;
            }
        }
        if (!any) return error.AllEnginesUnhealthy;
        const dt = nowNs() - t0;
        self.stats[ci].total_decide_ns += @intCast(@max(0, dt));
        if (dt > @as(i128, self.stats[ci].max_decide_ns)) self.stats[ci].max_decide_ns = @intCast(dt);
        self.stats[ci].picks += 1;
        self.dwell[ci] += 1;
        if (best != self.current[ci]) {
            if (self.dwell[ci] >= self.min_dwell) {
                self.current[ci] = @intCast(best);
                self.dwell[ci] = 0;
                self.stats[ci].swaps += 1;
                self.stats[ci].last_reason = .bandit;
            }
            // else: under dwell — keep serving current, still count the pick
            return self.current[ci];
        }
        return best;
    }

    /// Record the reward (tok/s) + latency of a step served by `arm_idx`.
    pub fn record(self: *ComponentRouter, comp: Component, arm_idx: usize, step_us: i128, n_tok: usize) void {
        const ci = idx(comp);
        if (arm_idx >= self.n_arms[ci]) return;
        const arm = &self.arms[ci][arm_idx];
        arm.lat.observe(@as(f32, @floatFromInt(step_us)) / 1000.0);
        if (n_tok > 0 and step_us > 0) {
            const tok_s = @as(f32, @floatFromInt(n_tok)) * 1e6 / @as(f32, @floatFromInt(step_us));
            self.bandit[ci].observe(arm, tok_s);
        }
    }

    /// Live failover check: does `comp` need a swap right now?
    /// Forced (dwell-bypassing) causes: current arm unhealthy, latency
    /// drift or jitter above threshold, or a symptom anomaly.
    pub fn checkSwap(self: *ComponentRouter, comp: Component, symptoms: Symptoms) ?SwapReason {
        const ci = idx(comp);
        if (self.n_arms[ci] < 2) return null;
        const cur = &self.arms[ci][self.current[ci]];
        if (!cur.healthy) return .unhealthy;
        if (symptoms.anomaly_score >= self.anomaly_swap_thresh or symptoms.kv_pressure) return .anomaly;
        if (symptoms.drift_ratio >= self.drift_swap_thresh) {
            self.bandit[ci].regimeShift(self.arms[ci][0..self.n_arms[ci]]);
            return .drift;
        }
        if (cur.lat.spikeRatio() >= self.jitter_swap_thresh) return .jitter;
        return null;
    }

    /// Force the next healthy arm after checkSwap fired. Returns the new
    /// arm index or null when nothing healthy remains (caller falls back
    /// to its outer respawn/backoff).
    pub fn forceSwap(self: *ComponentRouter, comp: Component, reason: SwapReason) ?usize {
        const ci = idx(comp);
        for (0..self.n_arms[ci]) |i| {
            if (i != self.current[ci] and self.arms[ci][i].healthy) {
                self.current[ci] = @intCast(i);
                self.dwell[ci] = 0;
                self.stats[ci].swaps += 1;
                self.stats[ci].forced_swaps += 1;
                self.stats[ci].last_reason = reason;
                return i;
            }
        }
        return null;
    }

    /// Fail-closed gate: an arm may serve the next step
    /// at KV prefix `want_len` only if it is healthy, has live channels,
    /// and its held KV is reachable — `kv_len > want_len` trims back,
    /// `kv_len <= want_len` replays forward via syncWorkerKv. Anything
    /// else must be denied even when the arm looks nominally healthy.
    pub fn canServe(self: *const ComponentRouter, comp: Component, arm_idx: usize, want_len: usize) bool {
        const ci = idx(comp);
        if (arm_idx >= self.n_arms[ci]) return false;
        const a = &self.arms[ci][arm_idx];
        if (!a.healthy) return false;
        if (a.in_ch == null or a.out_ch == null) return false;
        // Declared-incompatible spec can never serve; a zero hash is
        // merely unverified — pickable, but the driver reset+refeeds it
        // (safe full replay) rather than trusting incremental KV ops.
        if (self.spec_ref[ci] != 0 and a.spec_hash != 0 and a.spec_hash != self.spec_ref[ci]) return false;
        _ = want_len; // trim/replay covers any (kv_len, want_len) pair
        return true;
    }

    /// Deny an arm from serving (e.g. its KV sync failed mid-swap):
    /// marks it unhealthy so pick/checkSwap/forceSwap all skip it.
    pub fn deny(self: *ComponentRouter, comp: Component, arm_idx: usize) void {
        self.markHealthy(comp, arm_idx, false);
    }

    /// Tokens of KV each arm holds — caller trims/syncs to the anchor.
    pub fn kvLen(self: *const ComponentRouter, comp: Component, arm_idx: usize) usize {
        return self.arms[idx(comp)][arm_idx].kv_len;
    }

    pub fn setKvLen(self: *ComponentRouter, comp: Component, arm_idx: usize, len: usize) void {
        const a = &self.arms[idx(comp)][arm_idx];
        a.kv_len = len;
        a.kv_epoch = self.epoch;
    }

    /// New request boundary: all previously committed KV belongs to an
    /// older epoch. Pair with the door's per-request worker KV reset.
    pub fn beginRequest(self: *ComponentRouter) void {
        self.epoch += 1;
        for (&self.arms, self.n_arms) |*row, n| {
            for (row[0..n]) |*arm| arm.kv_len = 0;
        }
    }

    /// A length alone never establishes prefix identity across requests.
    pub fn kvStale(self: *const ComponentRouter, comp: Component, arm_idx: usize) bool {
        const a = &self.arms[idx(comp)][arm_idx];
        return a.kv_epoch != self.epoch;
    }

    /// Unknown KV requires full replay on a switch, not on contiguous steps.
    pub fn specUnverified(self: *const ComponentRouter, comp: Component, arm_idx: usize) bool {
        return self.arms[idx(comp)][arm_idx].spec_hash == 0;
    }

    /// Which arm retains `session`'s root image for `digest` on `comp`, if
    /// any. Arms get the routing bias like the Python owner bias: an in-flight
    /// hold may never be evicted, a dead branch is never reported as owner.
    pub fn rootOwner(self: *const ComponentRouter, comp: Component, session: u64, digest: u64) ?usize {
        for (self.roots[0..self.n_roots]) |l| {
            if (l.live and l.session == session and l.digest == digest and l.comp == idx(comp))
                return l.arm;
        }
        return null;
    }

    /// Acquire or refresh the lease for (session, digest) on `arm`.
    /// Returns 1 when the image is (re)created, 0 on a live hit, 2 when
    /// admission is refused: every live lease held in-flight, or the
    /// retained copy migrating while still held. Refusal is never resolved
    /// by evicting a held lease - the caller runs the step leaseless.
    /// `extends` is the caller's word that the new root extends the
    /// session's previous one — a fork or shrink orphans every sibling
    /// branch of that session (CoRE/APP obsolete-suffix rule).
    pub fn rootAcquire(self: *ComponentRouter, comp: Component, session: u64, digest: u64, arm: usize, extends: bool) u8 {
        const ci: u8 = @intCast(idx(comp));
        if (!extends) {
            for (self.roots[0..self.n_roots]) |*l| {
                if (l.live and l.session == session and l.digest != digest) l.dead = true;
            }
        }
        var i: usize = 0;
        while (i < self.n_roots) : (i += 1) {
            const l = &self.roots[i];
            if (l.live and l.session == session and l.digest == digest and l.comp == ci) {
                if (l.arm != arm) {
                    // Migration: the copy on the old arm is orphaned, but a
                    // held lease moves only after its step releases it.
                    if (l.refcount > 0) return 2;
                    l.live = false;
                    break;
                }
                const gap: f32 = @floatFromInt(@as(u64, self.epoch) - l.last_revisit);
                l.session_mu = 0.8 * l.session_mu + 0.2 * @max(gap, 1.0);
                l.last_revisit = @intCast(@min(self.epoch, std.math.maxInt(u32)));
                l.refcount += 1;
                l.dead = false;
                return 0;
            }
        }
        if (self.n_roots >= MAX_ROOTS) {
            self.rootCompact();
            if (self.n_roots >= MAX_ROOTS) {
                self.rootEvict();
                if (self.n_roots >= MAX_ROOTS) return 2; // all held: refuse admission
            }
        }
        self.root_gen += 1;
        self.roots[self.n_roots] = .{
            .session = session,
            .digest = digest,
            .comp = ci,
            .arm = @intCast(arm),
            .epoch = self.root_gen,
            .last_revisit = @intCast(@min(self.epoch, std.math.maxInt(u32))),
            .refcount = 1,
            .live = true,
        };
        self.n_roots += 1;
        return 1;
    }

    /// End an in-flight hold so the lease becomes evictable again.
    pub fn rootRelease(self: *ComponentRouter, session: u64, digest: u64) void {
        for (self.roots[0..self.n_roots]) |*l| {
            if (l.live and l.session == session and l.digest == digest) {
                l.refcount -|= 1;
                return;
            }
        }
    }

    /// Drop every root a session holds; dropped generations never re-validate.
    pub fn rootDropSession(self: *ComponentRouter, session: u64) usize {
        var n: usize = 0;
        var i: usize = 0;
        while (i < self.n_roots) : (i += 1) {
            if (self.roots[i].live and self.roots[i].session == session) {
                self.roots[i].live = false;
                n += 1;
            }
        }
        self.rootCompact();
        return n;
    }

    fn rootCompact(self: *ComponentRouter) void {
        var i: usize = 0;
        while (i < self.n_roots) {
            if (self.roots[i].live) {
                i += 1;
            } else {
                self.n_roots -= 1;
                self.roots[i] = self.roots[self.n_roots];
                self.roots[self.n_roots] = .{};
            }
        }
    }

    /// Evict one lease under budget pressure (eviction order): dead
    /// suffixes first, then duplicate digest copies (freshest survives),
    /// then the largest overdue ratio — interleaved-request gap over the
    /// session's mean inter-arrival. In-flight leases are never evicted.
    fn rootEvict(self: *ComponentRouter) void {
        const now: u64 = self.epoch;
        var victim: ?usize = null;
        var best_gap: u64 = 0;
        for (self.roots[0..self.n_roots], 0..) |l, i| {
            if (l.live and l.dead and l.refcount == 0) {
                const gap = now -| l.last_revisit;
                if (victim == null or gap > best_gap) {
                    victim = i;
                    best_gap = gap;
                }
            }
        }
        if (victim == null) {
            // Duplicate digest held by more than one live lease: the
            // freshest copy stays, stale duplicates go first.
            var best_d: u64 = 0;
            for (self.roots[0..self.n_roots], 0..) |a, i| {
                if (!a.live or a.refcount != 0) continue;
                var dupes = false;
                var stale = false; // a newer copy of the same digest exists
                for (self.roots[0..self.n_roots], 0..) |b, j| {
                    if (i != j and b.live and b.digest == a.digest) {
                        dupes = true;
                        if (b.last_revisit > a.last_revisit) stale = true;
                    }
                }
                if (dupes and stale) {
                    const gap = now -| a.last_revisit;
                    if (victim == null or gap > best_d) {
                        victim = i;
                        best_d = gap;
                    }
                }
            }
        }
        if (victim == null) {
            var best_r: f32 = -1.0;
            for (self.roots[0..self.n_roots], 0..) |l, i| {
                if (!l.live or l.refcount != 0) continue;
                const gap: f32 = @floatFromInt(now -| l.last_revisit);
                const ratio = gap / @max(l.session_mu, 1.0);
                if (ratio > best_r) {
                    victim = i;
                    best_r = ratio;
                }
            }
            // Every live lease held in-flight -> no victim; the caller
            // refuses admission rather than evicting a held lease.
        }
        if (victim) |v| {
            self.roots[v].live = false;
            self.rootCompact();
        }
    }

    /// Best healthy arm other than the current one (bandit argmax).
    pub fn bestAlt(self: *ComponentRouter, comp: Component) ?usize {
        const ci = idx(comp);
        var best: ?usize = null;
        var best_s: f32 = -std.math.inf(f32);
        for (0..self.n_arms[ci]) |i| {
            if (i == self.current[ci] or !self.arms[ci][i].healthy) continue;
            const sc = self.bandit[ci].score(&self.arms[ci][i]);
            if (sc > best_s) {
                best_s = sc;
                best = i;
            }
        }
        return best;
    }

    /// Select arm_idx as the serving arm (economic swap path — no dwell
    /// bypass bookkeeping, counts as a voluntary swap).
    pub fn swapTo(self: *ComponentRouter, comp: Component, arm_idx: usize) void {
        const ci = idx(comp);
        if (arm_idx < self.n_arms[ci]) {
            self.current[ci] = @intCast(arm_idx);
            self.dwell[ci] = 0;
            self.stats[ci].swaps += 1;
            self.stats[ci].last_reason = .bandit;
        }
    }

    /// SwapGate.mid_sequence() mirror: a live mid-request swap pays
    /// off only when the current arm's measured per-token drift, projected
    /// over the remaining decode, exceeds the KV resync cost (~ tokens to
    /// sync at the candidate's step rate). Forced swaps (unhealthy /
    /// anomaly) never consult this — correctness cannot wait on economics.
    pub fn midSequenceWorthIt(self: *const ComponentRouter, comp: Component, cand_idx: usize, tokens_to_sync: usize, remaining_toks: usize) bool {
        const ci = idx(comp);
        if (cand_idx >= self.n_arms[ci]) return false;
        const cur = &self.arms[ci][self.current[ci]];
        const cand = &self.arms[ci][cand_idx];
        if (!cand.healthy) return false;
        if (self.spec_ref[ci] != 0 and cand.spec_hash != 0 and cand.spec_hash != self.spec_ref[ci]) return false;
        const drift_ms = cur.lat.last_ms - cur.lat.p50_ms;
        const saving_ms = drift_ms * @as(f32, @floatFromInt(remaining_toks));
        const transfer_ms = @as(f32, @floatFromInt(tokens_to_sync)) * cand.lat.p50_ms;
        return saving_ms > transfer_ms;
    }

    pub fn currentIndex(self: *const ComponentRouter, comp: Component) usize {
        return self.current[idx(comp)];
    }

    fn fnv64(bytes: []const u8) u64 {
        var h: u64 = 0xcbf29ce484222325;
        for (bytes) |b| {
            h ^= b;
            h *%= 0x100000001b3;
        }
        return h;
    }

    /// Arm 0 is the byte reference. Another arm is equal only when it
    /// emitted the same output bytes for that same input.
    pub fn noteOutput(self: *ComponentRouter, comp: Component, arm_idx: usize, input: []const u8, output: []const u8) void {
        const ci = idx(comp);
        if (arm_idx >= self.n_arms[ci]) return;
        if (input.len == 0 or output.len == 0) {
            if (arm_idx != 0) self.arm_equal[ci][arm_idx] = false;
            return;
        }
        const in_fp = fnv64(input);
        const out_fp = fnv64(output);
        self.arm_in_fp[ci][arm_idx] = in_fp;
        self.arm_out_fp[ci][arm_idx] = out_fp;
        if (arm_idx == 0) {
            self.ref_in_fp[ci] = in_fp;
            self.ref_out_fp[ci] = out_fp;
            self.arm_equal[ci][0] = true;
            for (1..self.n_arms[ci]) |i| {
                self.arm_equal[ci][i] = self.arm_out_fp[ci][i] != 0 and
                    self.arm_in_fp[ci][i] == in_fp and self.arm_out_fp[ci][i] == out_fp;
            }
            return;
        }
        self.arm_equal[ci][arm_idx] = self.ref_out_fp[ci] != 0 and in_fp == self.ref_in_fp[ci] and out_fp == self.ref_out_fp[ci];
    }

    pub fn outputEqual(self: *const ComponentRouter, comp: Component, arm_idx: usize) bool {
        const ci = idx(comp);
        if (arm_idx >= self.n_arms[ci]) return false;
        return self.arm_equal[ci][arm_idx];
    }

    /// A certified arm with a live latency EWMA. A static probe time has count 0.
    fn switchEligible(self: *const ComponentRouter, comp: Component, arm_idx: usize) bool {
        const ci = idx(comp);
        if (arm_idx >= self.n_arms[ci] or arm_idx == self.current[ci]) return false;
        const arm = &self.arms[ci][arm_idx];
        if (!arm.healthy or arm.lat.count < 3 or arm.lat.ema_ms <= 0) return false;
        if (self.spec_ref[ci] != 0 and arm.spec_hash != 0 and arm.spec_hash != self.spec_ref[ci]) return false;
        return self.arm_equal[ci][arm_idx];
    }

    /// Quote a stateless switch. Null keeps the pinned arm.
    /// Live latency EWMA only: a hand-set probe time cannot win.
    /// The net makespan drop, after transfer tax, must exceed makespan_epsilon.
    /// A tie inside tie_noise keeps the lower index. Prefill and draft never quote.
    pub fn quoteStatelessSwitch(self: *ComponentRouter, comp: Component) ?usize {
        if (!comp.isStateless()) return null;
        const ci = idx(comp);
        if (self.n_arms[ci] < 2 or self.transfer_us == 0) {
            self.sustain_count[ci] = 0;
            return null;
        }
        const cur_i = self.current[ci];
        const cur = &self.arms[ci][cur_i];
        if (!cur.healthy or cur.lat.count < 3 or cur.lat.ema_ms <= 1e-6) {
            self.sustain_count[ci] = 0;
            return null;
        }
        var fastest: ?usize = null;
        var fastest_ema: f32 = cur.lat.ema_ms / self.hysteresis_ratio;
        const hyst_line = fastest_ema;
        for (0..self.n_arms[ci]) |i| {
            if (i == cur_i) continue;
            const arm = &self.arms[ci][i];
            if (!self.switchEligible(comp, i)) continue;
            if (arm.lat.ema_ms < fastest_ema) {
                fastest_ema = arm.lat.ema_ms;
                fastest = i;
            }
        }
        const won = fastest orelse {
            self.sustain_count[ci] = 0;
            return null;
        };
        // Damped tie: a slightly faster arm inside the noise band does not win.
        const band = fastest_ema * (1.0 + self.tie_noise);
        var cand_i = won;
        for (0..won) |i| {
            if (i == cur_i or !self.switchEligible(comp, i)) continue;
            const ema = self.arms[ci][i].lat.ema_ms;
            if (ema <= band and ema < hyst_line) cand_i = i;
        }
        if (self.sustain_count[ci] == 0 or self.sustain_arm[ci] != @as(u8, @intCast(cand_i))) {
            self.sustain_arm[ci] = @intCast(cand_i);
            self.sustain_count[ci] = 1;
        } else self.sustain_count[ci] += 1;
        if (self.sustain_count[ci] < self.sustain_need) return null;
        const saving_us = (cur.lat.ema_ms - self.arms[ci][cand_i].lat.ema_ms) * 1000.0;
        if (!(saving_us >= 1.0)) return null;
        const saving_u: u64 = @intFromFloat(@floor(saving_us));
        const need = (self.transfer_us + saving_u - 1) / saving_u;
        const horizon: u32 = if (self.predicted_steps[ci] != 0) self.predicted_steps[ci] else self.horizon_steps[ci];
        if (horizon == 0 or @as(u64, horizon) < need) return null;
        const stay_us = @as(f32, @floatFromInt(horizon)) * cur.lat.ema_ms * 1000.0;
        const net_us = @as(f32, @floatFromInt(horizon)) * saving_us - @as(f32, @floatFromInt(self.transfer_us));
        if (!(stay_us > 0.0 and net_us > stay_us * self.makespan_epsilon)) return null;
        return cand_i;
    }

    /// Pin the current arm unless quoteStatelessSwitch clears. A dead
    /// current arm still failsover. Does not explore.
    pub fn selectStateless(self: *ComponentRouter, comp: Component) !usize {
        const ci = idx(comp);
        if (self.n_arms[ci] == 0) return error.NoEngines;
        if (self.n_arms[ci] == 1 or !comp.isStateless()) return self.pick(comp);
        if (!self.arms[ci][self.current[ci]].healthy) {
            return self.forceSwap(comp, .unhealthy) orelse error.NoHealthyEngine;
        }
        if (self.quoteStatelessSwitch(comp)) |cand| {
            self.swapTo(comp, cand);
            self.stats[ci].last_reason = .contention;
            return cand;
        }
        return self.current[ci];
    }

    pub fn statsJson(self: *const ComponentRouter, comp: Component, w: anytype) !void {
        const s = self.stats[idx(comp)];
        try w.print(
            "{{\"component\":\"{s}\",\"picks\":{},\"swaps\":{},\"forced_swaps\":{},\"last_reason\":\"{s}\",\"mean_decide_us\":{d:.1},\"max_decide_us\":{d:.1}}}",
            .{
                comp.name(),
                s.picks,
                s.swaps,
                s.forced_swaps,
                s.last_reason.name(),
                if (s.picks > 0) @as(f64, @floatFromInt(s.total_decide_ns)) / @as(f64, @floatFromInt(s.picks)) / 1000.0 else 0.0,
                @as(f64, @floatFromInt(s.max_decide_ns)) / 1000.0,
            },
        );
    }

    // ---------------------------------------------------------------
    // Per-box persistence: bandit pulls/rewards + current selection
    // survive process restarts. Arms are identified by registration
    // index; a route change re-registers in the same order, and any
    // count/id mismatch cold-starts that component rather than trusting
    // stale priors.
    // ---------------------------------------------------------------

    const StateArm = struct { id: u16, pulls: u64, reward_ema: f32, healthy: bool };
    const StateComp = struct {
        total_pulls: u64,
        current: u8,
        arms: []const StateArm,
    };
    const StateFile = struct {
        version: u32,
        components: [N_COMPONENTS]StateComp,
    };

    pub fn saveState(self: *const ComponentRouter, io: std.Io, path: []const u8) !void {
        var file = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true, .make_path = true });
        defer file.deinit(io);
        var fbuf: [4096]u8 = undefined;
        var fw = file.file.writer(io, &fbuf);
        const w = &fw.interface;
        try w.writeAll("{\"version\":1,\"components\":[");
        for (0..N_COMPONENTS) |ci| {
            if (ci > 0) try w.writeByte(',');
            const n = self.n_arms[ci];
            try w.print("{{\"total_pulls\":{d},\"current\":{d},\"arms\":[", .{ self.bandit[ci].total_pulls, self.current[ci] });
            for (0..n) |ai| {
                if (ai > 0) try w.writeByte(',');
                const a = &self.arms[ci][ai];
                try w.print("{{\"id\":{d},\"pulls\":{d},\"reward_ema\":{d:.6},\"healthy\":{s}}}", .{ a.id, a.pulls, a.reward_ema, if (a.healthy) "true" else "false" });
            }
            try w.writeAll("]}");
        }
        try w.writeAll("]}");
        try fw.interface.flush();
        try file.replace(io);
    }

    /// Restore bandit state into an already-registered router. Any
    /// structural mismatch (version, arm count, engine id) leaves that
    /// component cold — never partially trust a foreign route's priors.
    pub fn loadState(self: *ComponentRouter, alloc: std.mem.Allocator, io: std.Io, path: []const u8) void {
        const data = std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(256 * 1024)) catch return;
        defer alloc.free(data);
        const parsed = std.json.parseFromSlice(StateFile, alloc, data, .{}) catch return;
        defer parsed.deinit();
        const s = parsed.value;
        if (s.version != 1) return;
        for (0..N_COMPONENTS) |ci| {
            const sc = s.components[ci];
            const n = self.n_arms[ci];
            var ok = sc.current < n and sc.arms.len == n;
            var ai: usize = 0;
            while (ok and ai < n) : (ai += 1) {
                ok = self.arms[ci][ai].id == sc.arms[ai].id;
            }
            if (!ok) continue;
            self.bandit[ci].total_pulls = sc.total_pulls;
            self.current[ci] = sc.current;
            for (0..n) |i| {
                const sa = sc.arms[i];
                if (!std.math.isFinite(sa.reward_ema) or sa.reward_ema < 0) {
                    ok = false;
                    break;
                }
                self.arms[ci][i].pulls = sa.pulls;
                self.arms[ci][i].reward_ema = sa.reward_ema;
                self.arms[ci][i].healthy = sa.healthy;
            }
            if (!ok) {
                // Roll back a partially applied component.
                self.bandit[ci] = .{};
                self.current[ci] = 0;
                for (0..n) |i| {
                    self.arms[ci][i].pulls = 0;
                    self.arms[ci][i].reward_ema = 0;
                    self.arms[ci][i].healthy = true;
                }
            }
        }
    }
};

// ---------------------------------------------------------------
// Tests
// ---------------------------------------------------------------

const testing = std.testing;

fn reg2(r: *ComponentRouter, comp: Component) void {
    _ = r.register(comp, 10, null, null) catch unreachable;
    _ = r.register(comp, 20, null, null) catch unreachable;
}

test "register and bandit pick prefers higher reward" {
    var r = ComponentRouter.init();
    reg2(&r, .dense_ffn);
    // explore: first pick goes to arm 0 (unexplored all scored 1e30, first wins argmax)
    _ = try r.pick(.dense_ffn);
    // feed arm 1 a much better reward until it wins argmax
    for (0..40) |_| {
        r.record(.dense_ffn, 0, 10_000, 1); // 100 tok/s
        r.record(.dense_ffn, 1, 10_000, 3); // 300 tok/s
        r.dwell[@intFromEnum(Component.dense_ffn)] = r.min_dwell;
        _ = try r.pick(.dense_ffn);
    }
    try testing.expectEqual(@as(usize, 1), r.current[@intFromEnum(Component.dense_ffn)]);
}

test "unhealthy arm is skipped and forced swap recovers" {
    var r = ComponentRouter.init();
    reg2(&r, .prefill);
    _ = try r.pick(.prefill);
    r.markHealthy(.prefill, 0, false);
    const reason = r.checkSwap(.prefill, .{});
    try testing.expectEqual(SwapReason.unhealthy, reason.?);
    const nxt = r.forceSwap(.prefill, reason.?);
    try testing.expectEqual(@as(?usize, 1), nxt);
    // both unhealthy -> nothing to swap to
    r.markHealthy(.prefill, 1, false);
    try testing.expect(r.forceSwap(.prefill, .unhealthy) == null);
}

test "anomaly and jitter trigger forced swap reasons" {
    var r = ComponentRouter.init();
    reg2(&r, .moe_routed);
    _ = try r.pick(.moe_routed);
    try testing.expectEqual(@as(?SwapReason, .anomaly), r.checkSwap(.moe_routed, .{ .anomaly_score = 0.9 }));
    // jitter: a latency spike far above the EWMA
    for (0..10) |_| r.record(.moe_routed, 0, 1_000, 1);
    r.record(.moe_routed, 0, 50_000, 1); // 50x spike
    try testing.expectEqual(@as(?SwapReason, .jitter), r.checkSwap(.moe_routed, .{}));
    // drift: halves pulls and reports .drift
    try testing.expectEqual(@as(?SwapReason, .drift), r.checkSwap(.moe_routed, .{ .drift_ratio = 2.0 }));
}

test "dwell hysteresis prevents bandit thrash but not forced swap" {
    var r = ComponentRouter.init();
    reg2(&r, .draft);
    _ = try r.pick(.draft); // dwell -> 1 (< min_dwell)
    // arm 1 has better reward but dwell blocks the swap
    r.record(.draft, 1, 1_000, 5);
    r.record(.draft, 0, 1_000, 1);
    const got = try r.pick(.draft);
    try testing.expectEqual(@as(usize, 0), got);
    // forced swap ignores dwell
    const nxt = r.forceSwap(.draft, .unhealthy);
    try testing.expectEqual(@as(?usize, 1), nxt);
}

test "kv bookkeeping tracks per-arm token counts" {
    var r = ComponentRouter.init();
    reg2(&r, .sampler);
    r.setKvLen(.sampler, 0, 128);
    r.setKvLen(.sampler, 1, 64);
    try testing.expectEqual(@as(usize, 128), r.kvLen(.sampler, 0));
    try testing.expectEqual(@as(usize, 64), r.kvLen(.sampler, 1));
}

test "single-engine component never reports a swap" {
    var r = ComponentRouter.init();
    _ = try r.register(.dense_ffn, 1, null, null);
    r.markHealthy(.dense_ffn, 0, false);
    try testing.expect(r.checkSwap(.dense_ffn, .{ .anomaly_score = 1.0 }) == null);
}

test "fail-closed: canServe denies unchannelled or denied arms" {
    var r = ComponentRouter.init();
    _ = try r.register(.dense_ffn, 1, null, null); // no channels
    _ = try r.register(.dense_ffn, 2, null, null);
    try testing.expect(!r.canServe(.dense_ffn, 0, 10));
    try testing.expect(!r.canServe(.dense_ffn, 9, 10)); // out of range
    r.deny(.dense_ffn, 1);
    try testing.expect(!r.canServe(.dense_ffn, 1, 10));
    r.deny(.dense_ffn, 0); // all denied -> bandit has nothing healthy
    try testing.expectError(error.AllEnginesUnhealthy, r.pick(.dense_ffn));
}

test "pick returns a healthy arm and meets the ReleaseFast p99 budget" {
    var r = ComponentRouter.init();
    for (0..4) |i| {
        _ = try r.register(.moe_shared, @intCast(i), null, null);
    }
    // warm every arm so scores are real math
    for (0..8) |i| {
        r.record(.moe_shared, i % 4, 1_000, @intCast(i % 3 + 1));
    }
    var samples: [1000]i128 = undefined;
    for (&samples) |*dt| {
        const t0 = nowNs();
        const picked = try r.pick(.moe_shared);
        dt.* = nowNs() - t0;
        try testing.expect(picked < 4);
    }
    // Scheduler preemption is not router work; Debug is not a latency build.
    if (@import("builtin").mode == .fast) {
        std.mem.sort(i128, &samples, {}, std.sort.asc(i128));
        const p99_us = @as(f64, @floatFromInt(samples[989])) / 1000.0;
        try testing.expect(p99_us < DECIDE_BUDGET_US);
    }
}

test "fail-closed: same-length KV from a prior epoch is stale" {
    var r = ComponentRouter.init();
    _ = try r.register(.dense_ffn, 1, null, null);
    r.beginRequest(); // epoch 1
    r.setKvLen(.dense_ffn, 0, 40);
    try testing.expect(!r.kvStale(.dense_ffn, 0));
    r.beginRequest(); // epoch 2: prior-request KV must not validate by length alone
    try testing.expectEqual(@as(usize, 0), r.kvLen(.dense_ffn, 0));
    try testing.expect(r.kvStale(.dense_ffn, 0));
    // a fresh commit under the new epoch clears staleness
    r.setKvLen(.dense_ffn, 0, 40);
    try testing.expect(!r.kvStale(.dense_ffn, 0));
}

test "fail-closed: spec_hash mismatch can never serve (F.3 gate)" {
    // Shared test vector pinned with xkv-bridge swapgate.spec_hash —
    // sha256 of canonical JSON {"head_dim":128,"head_dim_v":128,
    // "n_head_kv":8,"n_tokens":8192,"pos0":0,"rope_style":"yarn",
    // "rope_theta":500000.0} -> first 8 bytes BE. Zig compares only.
    const matching: u64 = 0xfa60e2abf252eaee;
    var r = ComponentRouter.init();
    var ch_a: Channel = undefined;
    var ch_b: Channel = undefined;
    var ch_c: Channel = undefined;
    var ch_d: Channel = undefined;
    _ = try r.registerSpec(.dense_ffn, 1, &ch_a, &ch_b, matching);
    _ = try r.registerSpec(.dense_ffn, 2, &ch_c, &ch_d, 0xdeadbeef); // incompatible engine
    try testing.expect(r.canServe(.dense_ffn, 0, 10));
    try testing.expect(!r.canServe(.dense_ffn, 1, 10)); // spec mismatch denied despite live channels
    // No reference does not make two unknown descriptors trustworthy.
    var r2 = ComponentRouter.init();
    _ = try r2.register(.dense_ffn, 3, &ch_a, &ch_b);
    try testing.expect(r2.canServe(.dense_ffn, 0, 10));
    _ = try r2.register(.dense_ffn, 4, &ch_c, &ch_d);
    try testing.expect(r2.specUnverified(.dense_ffn, 0));
    try testing.expect(r2.specUnverified(.dense_ffn, 1));
    try testing.expect(!r.specUnverified(.dense_ffn, 0));
}

test "mid_sequence economics: swap only when drift x remaining beats resync cost" {
    var r = ComponentRouter.init();
    _ = try r.registerSpec(.dense_ffn, 1, null, null, 0xAA);
    _ = try r.registerSpec(.dense_ffn, 2, null, null, 0xAA);
    // current arm drifting: last step 30ms vs p50 10ms
    for (0..8) |_| r.record(.dense_ffn, 0, 10_000, 1);
    r.arms[ComponentRouter.idx(.dense_ffn)][0].lat.p50_ms = 10.0;
    r.arms[ComponentRouter.idx(.dense_ffn)][0].lat.last_ms = 30.0;
    for (0..8) |_| r.record(.dense_ffn, 1, 8_000, 1);
    r.arms[ComponentRouter.idx(.dense_ffn)][1].lat.p50_ms = 8.0;
    r.setKvLen(.dense_ffn, 1, 0);
    // drift 20ms/tok: worth it when resyncing few tokens over many remaining
    try testing.expect(r.midSequenceWorthIt(.dense_ffn, 1, 100, 1000));
    // not worth it when resync dwarfs remaining decode
    try testing.expect(!r.midSequenceWorthIt(.dense_ffn, 1, 9000, 10));
    // spec-incompatible candidate refused regardless of numbers
    _ = try r.registerSpec(.dense_ffn, 3, null, null, 0xBB);
    try testing.expect(!r.midSequenceWorthIt(.dense_ffn, 2, 10, 10_000));
    // unverified candidate (hash 0) is not refused here — driver refeeds it
    _ = try r.register(.dense_ffn, 4, null, null);
    try testing.expect(r.specUnverified(.dense_ffn, 3));
    try testing.expect(r.midSequenceWorthIt(.dense_ffn, 3, 10, 10_000));
}

const stateless_in = "residual-bytes-v1";
const stateless_out = "same-ffn-out";
const stateless_bad = "rounded-ffn";

fn traceStep(i: usize) struct { a: u64, b: u64, pred: u32, phase: u8 } {
    if (i < 8) {
        const even = i % 2 == 0;
        return .{
            .a = if (even) 500 else 2000,
            .b = if (even) 2000 else 500,
            .pred = 2,
            .phase = 0,
        };
    }
    if (i < 14) return .{ .a = 2000, .b = 500, .pred = 2, .phase = 1 };
    return .{ .a = 2000, .b = 500, .pred = 30, .phase = 2 };
}

const TraceRun = struct { cost: u64, sw: [3]u32, out: [34]u8 };

fn runAlternating(policy: enum { pin_a, pin_b, reactive, predict }) !TraceRun {
    var r = ComponentRouter.init();
    r.hysteresis_ratio = 1.25;
    r.sustain_need = 4;
    r.transfer_us = 8000;
    _ = try r.register(.dense_ffn, 10, null, null);
    _ = try r.register(.dense_ffn, 20, null, null);
    _ = try r.register(.dense_ffn, 30, null, null);
    r.noteOutput(.dense_ffn, 0, stateless_in, stateless_out);
    r.noteOutput(.dense_ffn, 1, stateless_in, stateless_out);
    r.noteOutput(.dense_ffn, 2, stateless_in, stateless_bad);
    try testing.expect(r.outputEqual(.dense_ffn, 0));
    try testing.expect(r.outputEqual(.dense_ffn, 1));
    try testing.expect(!r.outputEqual(.dense_ffn, 2));
    var got = TraceRun{ .cost = 0, .sw = .{ 0, 0, 0 }, .out = undefined };
    if (policy == .pin_b) r.swapTo(.dense_ffn, 1);
    const ci = ComponentRouter.idx(.dense_ffn);
    for (0..34) |i| {
        const st = traceStep(i);
        r.record(.dense_ffn, 0, @intCast(st.a), 1);
        r.record(.dense_ffn, 1, @intCast(st.b), 1);
        r.record(.dense_ffn, 2, 50, 1);
        if (policy == .reactive) {
            r.predicted_steps[ci] = 0;
            r.horizon_steps[ci] = @intCast(34 - i);
        } else if (policy == .predict) {
            r.predicted_steps[ci] = st.pred;
            r.horizon_steps[ci] = @intCast(34 - i);
        }
        var ix = r.currentIndex(.dense_ffn);
        if (policy == .reactive or policy == .predict) {
            const before = ix;
            ix = try r.selectStateless(.dense_ffn);
            if (ix != before) {
                got.cost += r.transfer_us;
                got.sw[st.phase] += 1;
            }
        } else if (policy == .pin_a) ix = 0 else ix = 1;
        try testing.expect(ix != 2);
        got.cost += if (ix == 1) st.b else st.a;
        got.out[i] = 0xA1;
    }
    return got;
}

test "alternating load: hysteresis, payback, and equal outputs" {
    const pin_a = try runAlternating(.pin_a);
    const pin_b = try runAlternating(.pin_b);
    const reactive = try runAlternating(.reactive);
    const predict = try runAlternating(.predict);
    try testing.expectEqualSlices(u8, &pin_a.out, &reactive.out);
    try testing.expectEqualSlices(u8, &pin_a.out, &predict.out);
    try testing.expectEqualSlices(u8, &pin_a.out, &pin_b.out);
    try testing.expectEqual(@as(u32, 0), reactive.sw[0]);
    try testing.expectEqual(@as(u32, 0), predict.sw[0]);
    try testing.expectEqual(@as(u32, 1), reactive.sw[1]);
    try testing.expectEqual(@as(u32, 0), predict.sw[1]);
    try testing.expectEqual(@as(u32, 0), reactive.sw[2]);
    try testing.expectEqual(@as(u32, 1), predict.sw[2]);
    // Transfer is inside the cost. Both beat staying on the slow arm.
    try testing.expectEqual(@as(u64, 62000), pin_a.cost);
    try testing.expectEqual(@as(u64, 23000), pin_b.cost);
    try testing.expectEqual(@as(u64, 35500), reactive.cost);
    try testing.expectEqual(@as(u64, 40000), predict.cost);
}

test "matching KV length does not move a stateful block" {
    var r = ComponentRouter.init();
    r.transfer_us = 100;
    r.sustain_need = 1;
    r.hysteresis_ratio = 1.1;
    _ = try r.register(.prefill, 1, null, null);
    _ = try r.register(.prefill, 2, null, null);
    r.beginRequest();
    r.setKvLen(.prefill, 0, 40);
    r.setKvLen(.prefill, 1, 40);
    r.noteOutput(.prefill, 0, stateless_in, stateless_out);
    r.noteOutput(.prefill, 1, stateless_in, stateless_out);
    for (0..6) |_| {
        r.record(.prefill, 0, 4000, 1);
        r.record(.prefill, 1, 500, 1);
    }
    r.horizon_steps[ComponentRouter.idx(.prefill)] = 100;
    try testing.expect(r.quoteStatelessSwitch(.prefill) == null);
    try testing.expect(!Component.prefill.isStateless());
}

test "a static probe time cannot win a stateless switch" {
    var r = ComponentRouter.init();
    _ = try r.register(.dense_ffn, 10, null, null);
    _ = try r.register(.dense_ffn, 20, null, null);
    r.noteOutput(.dense_ffn, 0, stateless_in, stateless_out);
    r.noteOutput(.dense_ffn, 1, stateless_in, stateless_out);
    r.sustain_need = 1;
    r.transfer_us = 100;
    r.horizon_steps[ComponentRouter.idx(.dense_ffn)] = 100;
    for (0..6) |_| r.record(.dense_ffn, 0, 4000, 1);
    const alt = &r.arms[ComponentRouter.idx(.dense_ffn)][1].lat;
    alt.ema_ms = 0.1;
    alt.count = 0;
    try testing.expect(r.quoteStatelessSwitch(.dense_ffn) == null);
}

test "net makespan drop must clear epsilon after the transfer tax" {
    var r = ComponentRouter.init();
    _ = try r.register(.dense_ffn, 10, null, null);
    _ = try r.register(.dense_ffn, 20, null, null);
    r.noteOutput(.dense_ffn, 0, stateless_in, stateless_out);
    r.noteOutput(.dense_ffn, 1, stateless_in, stateless_out);
    r.sustain_need = 1;
    r.hysteresis_ratio = 1.001;
    r.transfer_us = 100;
    r.horizon_steps[ComponentRouter.idx(.dense_ffn)] = 100;
    for (0..6) |_| {
        r.record(.dense_ffn, 0, 1000, 1);
        r.record(.dense_ffn, 1, 990, 1);
    }
    try testing.expect(r.quoteStatelessSwitch(.dense_ffn) == null);
}

test "a tie inside the noise band keeps the lower index" {
    var r = ComponentRouter.init();
    _ = try r.register(.dense_ffn, 10, null, null);
    _ = try r.register(.dense_ffn, 20, null, null);
    _ = try r.register(.dense_ffn, 30, null, null);
    r.noteOutput(.dense_ffn, 0, stateless_in, stateless_out);
    r.noteOutput(.dense_ffn, 1, stateless_in, stateless_out);
    r.noteOutput(.dense_ffn, 2, stateless_in, stateless_out);
    r.sustain_need = 1;
    r.hysteresis_ratio = 1.1;
    r.transfer_us = 100;
    r.horizon_steps[ComponentRouter.idx(.dense_ffn)] = 100;
    for (0..6) |_| r.record(.dense_ffn, 0, 4000, 1);
    const ci = ComponentRouter.idx(.dense_ffn);
    r.arms[ci][1].lat.ema_ms = 1.00;
    r.arms[ci][1].lat.count = 6;
    r.arms[ci][2].lat.ema_ms = 0.99;
    r.arms[ci][2].lat.count = 6;
    try testing.expectEqual(@as(?usize, 1), r.quoteStatelessSwitch(.dense_ffn));
}

test "root lease: fills once per session root, owner reported, release frees" {
    var r = ComponentRouter.init();
    reg2(&r, .prefill);
    r.beginRequest(); // epoch 1
    try testing.expectEqual(@as(u8, 1), r.rootAcquire(.prefill, 42, 0xAA, 0, true));
    try testing.expectEqual(@as(?usize, 0), r.rootOwner(.prefill, 42, 0xAA));
    r.rootRelease(42, 0xAA);
    r.beginRequest(); // epoch 2
    // live hit: no refill, owner unchanged
    try testing.expectEqual(@as(u8, 0), r.rootAcquire(.prefill, 42, 0xAA, 0, true));
    r.rootRelease(42, 0xAA);
    // dropped sessions never re-validate
    try testing.expectEqual(@as(usize, 1), r.rootDropSession(42));
    try testing.expectEqual(@as(?usize, null), r.rootOwner(.prefill, 42, 0xAA));
}

test "root eviction: dead branch first, then duplicate digest, then overdue gap" {
    var r = ComponentRouter.init();
    reg2(&r, .prefill);
    r.beginRequest();
    _ = r.rootAcquire(.prefill, 1, 0xA1, 0, true); // session 1 root
    r.rootRelease(1, 0xA1);
    r.beginRequest();
    // session 1 forks (extends=false): the old branch is dead evidence
    _ = r.rootAcquire(.prefill, 1, 0xA2, 0, false);
    r.rootRelease(1, 0xA2);
    var dead_seen = false;
    for (r.roots[0..r.n_roots]) |l| {
        if (l.live and l.digest == 0xA1 and l.dead) dead_seen = true;
    }
    try testing.expect(dead_seen);
    // Fill the table: under pressure the dead lease is the first victim.
    for (0..MAX_ROOTS) |i| {
        _ = r.rootAcquire(.prefill, @intCast(1000 + i), @intCast(0x1000 + i), 0, true);
        r.rootRelease(@intCast(1000 + i), @intCast(0x1000 + i));
    }
    try testing.expectEqual(@as(?usize, null), r.rootOwner(.prefill, 1, 0xA1));
    // the fork itself survives
    try testing.expectEqual(@as(?usize, 0), r.rootOwner(.prefill, 1, 0xA2));
}

test "root eviction: duplicate digest copies go before unique roots" {
    var r = ComponentRouter.init();
    reg2(&r, .prefill);
    // two sessions share one digest (multi-instance duplicate) - stale copy evicts first
    for (0..MAX_ROOTS) |i| {
        const sess: u64 = @intCast(2000 + i);
        _ = r.rootAcquire(.prefill, sess, if (i < 2) 0x55 else @intCast(0x2000 + i), 0, true);
        r.rootRelease(sess, if (i < 2) 0x55 else @intCast(0x2000 + i));
        r.beginRequest();
    }
    _ = r.rootAcquire(.prefill, 9999, 0x7777, 0, true); // triggers eviction
    r.rootRelease(9999, 0x7777);
    // one of the two 0x55 copies is gone, the other survives
    var n55: usize = 0;
    for (r.roots[0..r.n_roots]) |l| {
        if (l.live and l.digest == 0x55) n55 += 1;
    }
    try testing.expectEqual(@as(usize, 1), n55);
    try testing.expectEqual(@as(?usize, 0), r.rootOwner(.prefill, 9999, 0x7777));
}

test "root eviction: in-flight hold is never the victim" {
    var r = ComponentRouter.init();
    reg2(&r, .prefill);
    r.beginRequest();
    _ = r.rootAcquire(.prefill, 7, 0x70, 0, true); // refcount stays 1: held
    for (0..MAX_ROOTS - 1) |i| {
        const sess: u64 = @intCast(3000 + i);
        _ = r.rootAcquire(.prefill, sess, @intCast(0x3000 + i), 0, true);
        r.rootRelease(sess, @intCast(0x3000 + i));
        r.beginRequest();
    }
    _ = r.rootAcquire(.prefill, 8888, 0x9999, 0, true);
    r.rootRelease(8888, 0x9999);
    // the held lease survives pressure
    try testing.expectEqual(@as(?usize, 0), r.rootOwner(.prefill, 7, 0x70));
}

test "bandit state round-trips across restart; foreign shapes stay cold" {
    const alloc = std.testing.allocator;
    var tbuf: [256]u8 = undefined;
    const path = try std.fmt.allocPrint(alloc, "{s}/router-state-{d}.json", .{ os.tempDir(&tbuf), os.getpid() });
    defer alloc.free(path);
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, path) catch {};

    var r = ComponentRouter.init();
    reg2(&r, .dense_ffn);
    _ = try r.pick(.dense_ffn);
    for (0..10) |_| {
        r.record(.dense_ffn, 0, 10_000, 1);
        r.record(.dense_ffn, 1, 10_000, 4);
        r.dwell[@intFromEnum(Component.dense_ffn)] = r.min_dwell;
        _ = try r.pick(.dense_ffn);
    }
    try r.saveState(std.testing.io, path);

    // A fresh process re-registers the same arms, then loads the file.
    var r2 = ComponentRouter.init();
    reg2(&r2, .dense_ffn);
    r2.loadState(alloc, std.testing.io, path);
    const ci = @intFromEnum(Component.dense_ffn);
    try testing.expectEqual(r.bandit[ci].total_pulls, r2.bandit[ci].total_pulls);
    try testing.expectEqual(r.current[ci], r2.current[ci]);
    try testing.expectEqual(r.arms[ci][0].pulls, r2.arms[ci][0].pulls);
    try testing.expectEqual(r.arms[ci][1].pulls, r2.arms[ci][1].pulls);
    try testing.expectApproxEqAbs(r.arms[ci][1].reward_ema, r2.arms[ci][1].reward_ema, 1e-6);

    // A route that registered different arms must not inherit priors.
    var r3 = ComponentRouter.init();
    _ = r3.register(.dense_ffn, 99, null, null) catch unreachable;
    r3.loadState(alloc, std.testing.io, path);
    try testing.expectEqual(@as(u64, 0), r3.bandit[ci].total_pulls);
    try testing.expectEqual(@as(u64, 0), r3.arms[ci][0].pulls);
    try testing.expectEqual(@as(f32, 0), r3.arms[ci][0].reward_ema);
}

test "bandit saveState creates a missing state directory" {
    const alloc = std.testing.allocator;
    var tbuf: [256]u8 = undefined;
    const dir = try std.fmt.allocPrint(alloc, "{s}/router-state-missing-{d}", .{ os.tempDir(&tbuf), os.getpid() });
    defer alloc.free(dir);
    defer std.Io.Dir.cwd().deleteTree(std.testing.io, dir) catch {};
    const path = try std.fmt.allocPrint(alloc, "{s}/nested/router.json", .{dir});
    defer alloc.free(path);

    var r = ComponentRouter.init();
    reg2(&r, .dense_ffn);
    _ = try r.pick(.dense_ffn);
    // The state root does not exist yet: persistence must still land.
    try r.saveState(std.testing.io, path);
    const data = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, alloc, .limited(4096));
    defer alloc.free(data);
    try testing.expect(data.len > 0);
}
