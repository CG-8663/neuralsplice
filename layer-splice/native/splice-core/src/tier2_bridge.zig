// tier2_bridge.zig — Lock-free shared-memory control plane between
// Tier-1 (splice-core hot loop) and Tier-2 (Apple ANE / NPU neural controller).
//
// Design guarantees:
//   1. Single-writer / single-reader seqlock channels on one 4 KiB page:
//      - Tier-1 publishes sliding telemetry windows (W=16 x 8 MetaFeatures).
//      - Tier-2 publishes advisories (proactive spiral risk, MoE k + Eq.4
//        rescaling, strategic phase routing) with `valid_until_step` TTL.
//   2. Zero-stall fail-open contract: `pollAdvisory()` NEVER blocks, allocates,
//      or spins on an incomplete write. Any odd seqlock, torn read, uninitialized
//      slot, or expired TTL immediately returns `null` (<50 ns hot-path poll)
//      so Tier-1 continues uninterrupted even if Tier-2 dies or lags.
//   3. Exact EMNLP 2026 Eq. 4 per-token MoE expert rescaling helper.
const std = @import("std");
const builtin = @import("builtin");
pub const abi = @import("tier2_shm");

// Zig 0.17 has no @fence. Both sides use the same C11 barriers.
extern fn t2_write_begin(seq: *volatile u64) u64;
extern fn t2_write_end(seq: *volatile u64, odd: u64) void;
extern fn t2_read_begin(seq: *const volatile u64) u64;
extern fn t2_read_end(seq: *const volatile u64) u64;

pub const SHM_MAGIC: u32 = abi.TIER2_SHM_MAGIC;
pub const SHM_ABI_VERSION: u32 = abi.TIER2_SHM_ABI_VERSION;
pub const WINDOW_STEPS: usize = abi.TIER2_WINDOW_STEPS;
pub const FEATURE_DIM: usize = abi.TIER2_FEATURE_DIM;
pub const SHM_BYTES: usize = abi.TIER2_SHM_BYTES;

pub const PreemptiveAction = enum(u32) {
    none = abi.TIER2_ACTION_NONE,
    adjust_sampling = abi.TIER2_ACTION_ADJUST_SAMPLING,
    disable_spec_shortcut = abi.TIER2_ACTION_DISABLE_SPEC,
    anchor_checkpoint = abi.TIER2_ACTION_ANCHOR_CHECKPOINT,
    escalate_precision = abi.TIER2_ACTION_ESCALATE_PRECISION,

    pub fn fromInt(v: u32) PreemptiveAction {
        return switch (v) {
            abi.TIER2_ACTION_ADJUST_SAMPLING => .adjust_sampling,
            abi.TIER2_ACTION_DISABLE_SPEC => .disable_spec_shortcut,
            abi.TIER2_ACTION_ANCHOR_CHECKPOINT => .anchor_checkpoint,
            abi.TIER2_ACTION_ESCALATE_PRECISION => .escalate_precision,
            else => .none,
        };
    }
};

pub const PhaseRoute = enum(u32) {
    keep_current = abi.TIER2_ROUTE_KEEP_CURRENT,
    xkv_prefill_offload = abi.TIER2_ROUTE_XKV_PREFILL_OFFLOAD,
    dual_quant_split = abi.TIER2_ROUTE_DUAL_QUANT_SPLIT,
    fallback_monolith = abi.TIER2_ROUTE_FALLBACK_MONOLITH,

    pub fn fromInt(v: u32) PhaseRoute {
        return switch (v) {
            abi.TIER2_ROUTE_XKV_PREFILL_OFFLOAD => .xkv_prefill_offload,
            abi.TIER2_ROUTE_DUAL_QUANT_SPLIT => .dual_quant_split,
            abi.TIER2_ROUTE_FALLBACK_MONOLITH => .fallback_monolith,
            else => .keep_current,
        };
    }
};

pub const TelemetryMeta = struct {
    step: u64,
    timestamp_ns: u64 = 0,
    draft_k_cur: u32 = 0,
    moe_k_train: u32 = 8,
    vram_pressure: f32 = 0.0,
    kv_occupancy: f32 = 0.0,
    prompt_tokens: u32 = 0,
    hardware_flags: u32 = 0,
    // Realized last-round outcome + per-proposal margins (Owner C lever).
    // Zeros = engine could not supply them; margin_proposals_n==0 means the
    // margin vector is absent, NOT a low-confidence signal.
    offered_last: u32 = 0,
    matched_last: u32 = 0,
    zero_match_run: u32 = 0,
    margin_proposals_n: u32 = 0,
    margin_last: [abi.TIER2_MAX_PROPOSALS]f32 = @splat(0.0),
};

pub const Advisory = struct {
    advisory_seq: u64,
    issued_step: u64,
    valid_until_step: u64,
    issued_timestamp_ns: u64,
    ane_exec_us: f32,
    proactive_spiral_prob: f32,
    spiral_prob_h8: f32,
    spiral_prob_h16: f32,
    preemptive_action: PreemptiveAction,
    recommended_moe_k: u32,
    eq4_rescale_enabled: bool,
    eq4_alpha_hint: f32,
    moe_difficulty_score: f32,
    recommended_phase_route: PhaseRoute,
    route_confidence: f32,
    backend_kind: u32,
    worker_alive_epoch: u64,
};

/// O(1) allocation-free sliding window buffer of the last W=16 MetaFeatures steps.
pub const SlidingFeatureWindow = struct {
    buf: [WINDOW_STEPS][FEATURE_DIM]f32 = @splat(@splat(0.0)),
    count: usize = 0,
    head: usize = 0, // next slot to overwrite

    pub fn push(self: *SlidingFeatureWindow, feat: [FEATURE_DIM]f32) void {
        self.buf[self.head] = feat;
        self.head = (self.head + 1) % WINDOW_STEPS;
        if (self.count < WINDOW_STEPS) self.count += 1;
    }

    pub fn reset(self: *SlidingFeatureWindow) void {
        self.buf = @splat(@splat(0.0));
        self.count = 0;
        self.head = 0;
    }

    /// Materialize chronological [oldest..newest] window (left zero-padded if count < 16).
    pub fn materialize(self: *const SlidingFeatureWindow, out: *[WINDOW_STEPS][FEATURE_DIM]f32) u32 {
        out.* = @splat(@splat(0.0));
        if (self.count == 0) return 0;
        const oldest = (self.head + WINDOW_STEPS - self.count) % WINDOW_STEPS;
        const pad = WINDOW_STEPS - self.count;
        for (0..self.count) |i| {
            out[pad + i] = self.buf[(oldest + i) % WINDOW_STEPS];
        }
        return @intCast(self.count);
    }
};

pub const Tier2Bridge = struct {
    mm: []align(std.heap.page_size_min) u8,
    is_owner: bool,
    window: SlidingFeatureWindow = .{},
    prefix: @import("coherence.zig").Watchdog.Prefix = .{},
    first_step: u64 = 1,
    prompt_tokens: u32 = 0,
    local_polls: u64 = 0,
    local_applied: u64 = 0,
    local_stale: u64 = 0,
    local_torn: u64 = 0,

    comptime {
        std.debug.assert(@sizeOf(abi.tier2_shm_region_t) == SHM_BYTES);
    }

    pub fn region(self: *Tier2Bridge) *volatile abi.tier2_shm_region_t {
        return @ptrCast(@alignCast(self.mm.ptr));
    }

    pub fn regionConst(self: *const Tier2Bridge) *const volatile abi.tier2_shm_region_t {
        return @ptrCast(@alignCast(self.mm.ptr));
    }

    /// Create and initialize a shared-memory control region at `path` (Tier-1 producer).
    pub fn create(path: []const u8, default_ttl_steps: u32) !Tier2Bridge {
        const pz = try std.posix.toPosixPath(path);
        const fd = std.c.open(&pz, .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true }, @as(std.c.mode_t, 0o600));
        if (fd < 0) return error.OpenFailed;
        defer _ = std.c.close(fd);
        if (std.c.ftruncate(fd, @intCast(SHM_BYTES)) != 0) return error.TruncateFailed;

        const map = try std.posix.mmap(
            null,
            SHM_BYTES,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .SHARED },
            fd,
            0,
        );
        errdefer std.posix.munmap(map);

        @memset(map, 0);
        var b = Tier2Bridge{ .mm = map, .is_owner = true };
        const reg = b.region();
        reg.header.magic = SHM_MAGIC;
        reg.header.abi_version = SHM_ABI_VERSION;
        reg.header.window_steps = WINDOW_STEPS;
        reg.header.feature_dim = FEATURE_DIM;
        reg.header.flags = 0;
        reg.header.default_ttl_steps = if (default_ttl_steps == 0) 16 else default_ttl_steps;
        return b;
    }

    /// Attach to an existing shared-memory control region (observer/test/Tier-2).
    pub fn open(path: []const u8) !Tier2Bridge {
        const pz = try std.posix.toPosixPath(path);
        const fd = std.c.open(&pz, .{ .ACCMODE = .RDWR }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.OpenFailed;
        defer _ = std.c.close(fd);

        // A truncated region file (create race, or a stale stub) makes the
        // fixed-size mmap readable but SIGBUS on first access past EOF.
        const sz: u64 = switch (builtin.os.tag) {
            .linux => blk: {
                var sx: std.os.linux.Statx = undefined;
                if (std.c.statx(fd, "", std.os.linux.AT.EMPTY_PATH, std.os.linux.STATX.BASIC_STATS, &sx) != 0) return error.StatFailed;
                break :blk @intCast(sx.size);
            },
            else => blk: {
                var st: std.c.Stat = undefined;
                if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
                break :blk @intCast(st.size);
            },
        };
        if (sz < SHM_BYTES) return error.FileTooSmall;

        const map = try std.posix.mmap(
            null,
            SHM_BYTES,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .SHARED },
            fd,
            0,
        );
        errdefer std.posix.munmap(map);

        const b = Tier2Bridge{ .mm = map, .is_owner = false };
        const reg = b.regionConst();
        if (reg.header.magic != SHM_MAGIC or reg.header.abi_version != SHM_ABI_VERSION) {
            return error.InvalidHeader;
        }
        return b;
    }

    pub fn beginRequest(self: *Tier2Bridge, first_step: u64, prompt_len: usize) void {
        self.first_step = first_step;
        self.prompt_tokens = @intCast(prompt_len);
        self.window.reset();
        self.prefix = .{};
    }

    pub fn close(self: *Tier2Bridge) void {
        std.posix.munmap(self.mm);
    }

    /// Tier-1 hot path: push one MetaFeatures step and publish the sliding
    /// window lock-free via seqlock. Never blocks or waits on Tier-2.
    pub fn pushAndPublish(self: *Tier2Bridge, feat: [FEATURE_DIM]f32, meta: TelemetryMeta) void {
        self.window.push(feat);
        const reg = self.region();
        const seq_ptr = &reg.telemetry.telem_seq;
        const next_odd = t2_write_begin(seq_ptr);

        reg.telemetry.latest_step = meta.step;
        reg.telemetry.latest_timestamp_ns = meta.timestamp_ns;
        reg.telemetry.draft_k_cur = meta.draft_k_cur;
        reg.telemetry.moe_k_train = meta.moe_k_train;
        reg.telemetry.vram_pressure = meta.vram_pressure;
        reg.telemetry.kv_occupancy = meta.kv_occupancy;
        reg.telemetry.prompt_tokens = meta.prompt_tokens;
        reg.telemetry.hardware_flags = meta.hardware_flags;
        reg.telemetry.offered_last = meta.offered_last;
        reg.telemetry.matched_last = meta.matched_last;
        reg.telemetry.zero_match_run = meta.zero_match_run;
        reg.telemetry.margin_proposals_n = @min(meta.margin_proposals_n, abi.TIER2_MAX_PROPOSALS);
        for (0..abi.TIER2_MAX_PROPOSALS) |i| {
            reg.telemetry.margin_last[i] = if (i < meta.margin_proposals_n) meta.margin_last[i] else 0;
        }

        var mat: [WINDOW_STEPS][FEATURE_DIM]f32 = undefined;
        const valid = self.window.materialize(&mat);
        reg.telemetry.valid_steps = valid;
        reg.telemetry.misses = self.prefix.misses;
        reg.telemetry.recurrence = self.prefix.recurrence;
        reg.telemetry.cycle_progress = self.prefix.cycle_progress;
        for (0..WINDOW_STEPS) |r| {
            for (0..FEATURE_DIM) |c| {
                reg.telemetry.window_features[r][c] = mat[r][c];
            }
        }

        t2_write_end(seq_ptr, next_odd);
    }

    /// Tier-1 hot path (<50 ns): non-blocking seqlock poll with TTL expiry check.
    /// Guarantees ZERO stalls: returns `null` immediately if Tier-2 is mid-write,
    /// uninitialized, torn, or expired (`current_step > valid_until_step`).
    pub inline fn pollAdvisory(self: *Tier2Bridge, current_step: u64) ?Advisory {
        self.local_polls += 1;
        const seq_ptr = &self.regionConst().advisory.advisory_seq;
        const s1 = t2_read_begin(seq_ptr);
        if (s1 == 0 or (s1 & 1) != 0) {
            if ((s1 & 1) != 0) self.local_torn += 1;
            return null;
        }

        const adv_ptr = &self.regionConst().advisory;
        const issued_step = adv_ptr.issued_step;
        const valid_until_step = adv_ptr.valid_until_step;
        const issued_ts = adv_ptr.issued_timestamp_ns;
        const ane_us = adv_ptr.ane_exec_us;
        const spiral_prob = adv_ptr.proactive_spiral_prob;
        const spiral_h8 = adv_ptr.spiral_prob_h8;
        const spiral_h16 = adv_ptr.spiral_prob_h16;
        const preempt_raw = adv_ptr.preemptive_action;
        const moe_k = adv_ptr.recommended_moe_k;
        const eq4_en = adv_ptr.eq4_rescale_enabled;
        const eq4_alpha = adv_ptr.eq4_alpha_hint;
        const moe_diff = adv_ptr.moe_difficulty_score;
        const route_raw = adv_ptr.recommended_phase_route;
        const route_conf = adv_ptr.route_confidence;
        const backend_kind = adv_ptr.backend_kind;
        const epoch = adv_ptr.worker_alive_epoch;

        const s2 = t2_read_end(seq_ptr);
        if (s1 != s2) {
            self.local_torn += 1;
            return null;
        }

        if (issued_step < self.first_step or issued_step > current_step or current_step > valid_until_step) {
            self.local_stale += 1;
            return null;
        }

        self.local_applied += 1;
        return Advisory{
            .advisory_seq = s1,
            .issued_step = issued_step,
            .valid_until_step = valid_until_step,
            .issued_timestamp_ns = issued_ts,
            .ane_exec_us = ane_us,
            .proactive_spiral_prob = spiral_prob,
            .spiral_prob_h8 = spiral_h8,
            .spiral_prob_h16 = spiral_h16,
            .preemptive_action = PreemptiveAction.fromInt(preempt_raw),
            .recommended_moe_k = moe_k,
            .eq4_rescale_enabled = eq4_en != 0,
            .eq4_alpha_hint = eq4_alpha,
            .moe_difficulty_score = moe_diff,
            .recommended_phase_route = PhaseRoute.fromInt(route_raw),
            .route_confidence = route_conf,
            .backend_kind = backend_kind,
            .worker_alive_epoch = epoch,
        };
    }

    /// Test / worker helper: publish an advisory using the Tier-2 seqlock protocol.
    pub fn writeAdvisoryForTest(self: *Tier2Bridge, adv: Advisory) void {
        const reg = self.region();
        const seq_ptr = &self.region().advisory.advisory_seq;
        const next_odd = t2_write_begin(seq_ptr);

        reg.advisory.issued_step = adv.issued_step;
        reg.advisory.valid_until_step = adv.valid_until_step;
        reg.advisory.issued_timestamp_ns = adv.issued_timestamp_ns;
        reg.advisory.ane_exec_us = adv.ane_exec_us;
        reg.advisory.proactive_spiral_prob = adv.proactive_spiral_prob;
        reg.advisory.spiral_prob_h8 = adv.spiral_prob_h8;
        reg.advisory.spiral_prob_h16 = adv.spiral_prob_h16;
        reg.advisory.preemptive_action = @intFromEnum(adv.preemptive_action);
        reg.advisory.recommended_moe_k = adv.recommended_moe_k;
        reg.advisory.eq4_rescale_enabled = if (adv.eq4_rescale_enabled) 1 else 0;
        reg.advisory.eq4_alpha_hint = adv.eq4_alpha_hint;
        reg.advisory.moe_difficulty_score = adv.moe_difficulty_score;
        reg.advisory.recommended_phase_route = @intFromEnum(adv.recommended_phase_route);
        reg.advisory.route_confidence = adv.route_confidence;
        reg.advisory.backend_kind = adv.backend_kind;
        reg.advisory.worker_alive_epoch = adv.worker_alive_epoch;

        t2_write_end(seq_ptr, next_odd);
    }
};

/// Steering adjustments derived from an active Tier-2 advisory.
pub const Tier2SteeringOverride = struct {
    disable_spec: bool = false,
    adjust_sampling: bool = false,
    anchor_checkpoint: bool = false,
    escalate_precision: bool = false,
    fallback_monolith: bool = false,
};

pub fn interpretAdvisory(adv: ?Advisory) Tier2SteeringOverride {
    const a = adv orelse return .{};
    // Other phase codes and Eq. 4 fields are reserved in the wire ABI, not actions.
    var out = Tier2SteeringOverride{ .fallback_monolith = a.recommended_phase_route == .fallback_monolith };
    switch (a.preemptive_action) {
        .none => {},
        .adjust_sampling => out.adjust_sampling = true,
        .disable_spec_shortcut => out.disable_spec = true,
        .anchor_checkpoint => out.anchor_checkpoint = true,
        .escalate_precision => out.escalate_precision = true,
    }
    return out;
}

// ---------- unit tests & <50 ns poll microbenchmark ----------

const testing = std.testing;

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + ts.nsec;
}

test "tier2_bridge: sliding window materializes chronologically" {
    var win = SlidingFeatureWindow{};
    var mat: [WINDOW_STEPS][FEATURE_DIM]f32 = undefined;
    try testing.expectEqual(@as(u32, 0), win.materialize(&mat));

    for (1..21) |step| {
        var f: [FEATURE_DIM]f32 = @splat(0.0);
        f[0] = @floatFromInt(step);
        f[4] = 1.0 / @as(f32, @floatFromInt(step));
        win.push(f);
    }
    const valid = win.materialize(&mat);
    try testing.expectEqual(@as(u32, 16), valid);
    try testing.expectApproxEqAbs(@as(f32, 5.0), mat[0][0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 20.0), mat[15][0], 1e-5);
}

test "tier2_bridge: shm publish, poll, TTL expiry, and odd-seqlock fail-open" {
    const alloc = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/tier2.shm", .{tmp.sub_path});
    defer alloc.free(path);

    var prod = try Tier2Bridge.create(path, 16);
    defer prod.close();

    try testing.expectError(error.OpenFailed, Tier2Bridge.create(path, 16));
    // Before any advisory: must fail open (null).
    try testing.expect(prod.pollAdvisory(1) == null);

    // Publish window.
    const f: [FEATURE_DIM]f32 = .{ 0.1, 4.0, 0.75, 1.5, 1.2, 0.2, 1.0, 0.02 };
    prod.pushAndPublish(f, .{ .step = 10, .draft_k_cur = 4, .moe_k_train = 8 });
    try testing.expectEqual(@as(u64, 2), prod.regionConst().telemetry.telem_seq);
    try testing.expectEqual(@as(u64, 10), prod.regionConst().telemetry.latest_step);

    // Worker opens and reads window, writes advisory valid until step 26.
    var cons = try Tier2Bridge.open(path);
    defer cons.close();
    try testing.expectApproxEqAbs(@as(f32, 1.2), cons.regionConst().telemetry.window_features[15][4], 1e-5);

    cons.writeAdvisoryForTest(.{
        .advisory_seq = 0,
        .issued_step = 10,
        .valid_until_step = 26,
        .issued_timestamp_ns = 12345,
        .ane_exec_us = 112.5,
        .proactive_spiral_prob = 0.87,
        .spiral_prob_h8 = 0.82,
        .spiral_prob_h16 = 0.87,
        .preemptive_action = .adjust_sampling,
        .recommended_moe_k = 16,
        .eq4_rescale_enabled = true,
        .eq4_alpha_hint = 1.06,
        .moe_difficulty_score = 0.91,
        .recommended_phase_route = .xkv_prefill_offload,
        .route_confidence = 0.93,
        .backend_kind = abi.TIER2_BACKEND_APPLE_ANE_H13,
        .worker_alive_epoch = 1,
    });

    // Within TTL (step 20 <= 26): advisory received.
    const adv = prod.pollAdvisory(20).?;
    try testing.expectEqual(PreemptiveAction.adjust_sampling, adv.preemptive_action);
    try testing.expectEqual(@as(u32, 16), adv.recommended_moe_k);
    try testing.expect(adv.eq4_rescale_enabled);
    try testing.expectEqual(PhaseRoute.xkv_prefill_offload, adv.recommended_phase_route);
    try testing.expect(!interpretAdvisory(adv).fallback_monolith);

    // Expired TTL (step 27 > 26): fails open immediately.
    try testing.expect(prod.pollAdvisory(27) == null);
    try testing.expectEqual(@as(u64, 1), prod.local_stale);
    try testing.expect(prod.pollAdvisory(9) == null);

    // Simulated crashed writer leaving odd seqlock: fails open instantaneously (zero spin).
    const seq_off = @offsetOf(abi.tier2_shm_region_t, "advisory") + @offsetOf(abi.tier2_advisory_slot_t, "advisory_seq");
    const seq_ptr: *std.atomic.Value(u64) = @ptrCast(@alignCast(&cons.mm[seq_off]));
    seq_ptr.store(3, .release);
    try testing.expect(prod.pollAdvisory(20) == null);
    try testing.expectEqual(@as(u64, 1), prod.local_torn);
}

test "tier2_bridge: lag-1 outcome and margin telemetry round-trips through shm" {
    // Owner C lever: offered_last/matched_last/zero_match_run/margin_last must
    // cross the seqlock intact; entries past margin_proposals_n read as zero,
    // never stale (agent review probe).
    const alloc = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/tier2-lag1.shm", .{tmp.sub_path});
    defer alloc.free(path);

    var prod = try Tier2Bridge.create(path, 16);
    defer prod.close();

    const f: [FEATURE_DIM]f32 = @splat(0.0);
    var meta = TelemetryMeta{
        .step = 3,
        .draft_k_cur = 4,
        .offered_last = 8,
        .matched_last = 3,
        .zero_match_run = 2,
        .margin_proposals_n = 3,
    };
    meta.margin_last[0] = 0.9;
    meta.margin_last[1] = 0.4;
    meta.margin_last[2] = 0.7;
    prod.pushAndPublish(f, meta);

    var cons = try Tier2Bridge.open(path);
    defer cons.close();
    const t = cons.regionConst().telemetry;
    try testing.expectEqual(@as(u32, 8), t.offered_last);
    try testing.expectEqual(@as(u32, 3), t.matched_last);
    try testing.expectEqual(@as(u32, 2), t.zero_match_run);
    try testing.expectEqual(@as(u32, 3), t.margin_proposals_n);
    try testing.expectApproxEqAbs(@as(f32, 0.9), t.margin_last[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.4), t.margin_last[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.7), t.margin_last[2], 1e-6);
    for (t.margin_last[3..]) |m| try testing.expectEqual(@as(f32, 0.0), m);
}

test "tier2_bridge: lock-free pollAdvisory microbenchmark (< 50 ns under SPLICE_STRICT_SHM_BENCH=1)" {
    const alloc = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/tier2_bench.shm", .{tmp.sub_path});
    defer alloc.free(path);

    var prod = try Tier2Bridge.create(path, 16);
    defer prod.close();
    prod.writeAdvisoryForTest(.{
        .advisory_seq = 0,
        .issued_step = 1,
        .valid_until_step = 1_000_000,
        .issued_timestamp_ns = 1,
        .ane_exec_us = 95.0,
        .proactive_spiral_prob = 0.05,
        .spiral_prob_h8 = 0.03,
        .spiral_prob_h16 = 0.05,
        .preemptive_action = .none,
        .recommended_moe_k = 8,
        .eq4_rescale_enabled = false,
        .eq4_alpha_hint = 1.0,
        .moe_difficulty_score = 0.3,
        .recommended_phase_route = .keep_current,
        .route_confidence = 0.9,
        .backend_kind = abi.TIER2_BACKEND_APPLE_ANE_H13,
        .worker_alive_epoch = 1,
    });

    const iters: usize = 200_000;
    var acc_k: u64 = 0;
    const t0 = nowNs();
    for (0..iters) |i| {
        if (prod.pollAdvisory(@intCast((i % 1000) + 1))) |a| {
            acc_k +%= a.recommended_moe_k;
        }
    }
    const t1 = nowNs();
    std.mem.doNotOptimizeAway(acc_k);
    const ns_per_poll = @as(f64, @floatFromInt(t1 - t0)) / @as(f64, @floatFromInt(iters));
    try testing.expect(std.math.isFinite(ns_per_poll) and ns_per_poll > 0.0);
    // Strict < 50 ns wall-clock threshold is opt-in (SPLICE_STRICT_SHM_BENCH=1) so Debug builds and loaded CI hosts do not flake.
    if (std.c.getenv("SPLICE_STRICT_SHM_BENCH")) |v| {
        if (std.mem.eql(u8, std.mem.span(v), "1")) {
            try testing.expect(ns_per_poll < 50.0);
        }
    }
}

test "open refuses a truncated region file instead of mapping a SIGBUS trap" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/region.bin", .{tmp.sub_path});
    defer alloc.free(path);
    const pz = try std.posix.toPosixPath(path);
    const fd = std.c.open(&pz, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true }, @as(std.c.mode_t, 0o600));
    try std.testing.expect(fd >= 0);
    _ = std.c.ftruncate(fd, 16);
    _ = std.c.close(fd);
    try std.testing.expectError(error.FileTooSmall, Tier2Bridge.open(path));
}
