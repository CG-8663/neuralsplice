// helios_cost.zig — occupancy-guarded adaptive draft-width cost model.
//
// Ported from Apache-2.0 NVIDIA/hyperflare-inference, the Helios speculative
// scheduler:
//   helios/src/scheduler/speculation.rs — PrefixEstimate / AcceptanceProfile
//   helios/src/scheduler/cost.rs        — packed-round durations, backward-min
//                                         clamp, spec context bins
//   helios/src/scheduler/policy.rs      — occupancy-weighted bucket scoring
//                                         (fix c8566a6c)
// SPDX-License-Identifier: Apache-2.0
//
// Rounds choose a (batch, width) VERIFY bucket by expected emitted tokens per
// measured nanosecond. Two pieces of the reference model matter here:
//
//   - Measured round costs live in a packed table indexed by (bin, batch,
//     width): one captured B×W graph covers every width up to its capacity,
//     filled with the minimum observed round time, and per-batch durations are
//     backward-min clamped so a wider shape never looks cheaper than a narrower
//     one it dominates.
//   - Occupancy guard: a candidate's bid is weighted by *actual active
//     execution occupancy* — served = min(active_streams, batch) — never by the
//     bucket's capacity. Without it an under-filled b4_w8 bucket can let its
//     clamped per-token estimate outbid the properly sized b1_w8 bucket at
//     concurrency 1 (hyperflare-inference c8566a6c: b4_w8 leakage on
//     eval_60 C=1 dropped from 1,076 rounds to 4).
//
// Acceptance is tracked per request as per-depth conditional probabilities
// (PrefixEstimate) whose evidence decays over generated tokens; prefix survival
// is their cumulative product, and expected tokens for a width is 1 plus the
// survival sum.
const std = @import("std");

pub const SPEC_DEEP_CONTEXT_THRESHOLD: u64 = 65_536;
pub const MAX_DEPTH: usize = 64;
pub const MAX_BATCH: usize = 64;
pub const MAX_WIDTH: usize = MAX_DEPTH + 1;
pub const MAX_SHAPES: usize = 256;

const PREFIX_ESTIMATE_HALF_LIFE: f64 = 32.0;
const PREFIX_ESTIMATE_MAX_WEIGHT: f64 = 40.0;

/// Speculative cost bin: shallow vs deep context (>= 64K committed tokens).
pub fn specContextBinForPos(max_pos: u64) usize {
    return @intFromBool(max_pos >= SPEC_DEEP_CONTEXT_THRESHOLD);
}

/// A bounded observation mean whose information ages as the request advances.
pub const PrefixEstimate = struct {
    mean: f64,
    weight: f64,
    observed_at: u32,

    pub fn new(mean: f64, generated: u32) PrefixEstimate {
        return .{ .mean = mean, .weight = 2.0, .observed_at = generated };
    }

    pub fn weightAt(self: *const PrefixEstimate, generated: u32) f64 {
        return self.weight *
            std.math.exp2(-@as(f64, @floatFromInt(generated -| self.observed_at)) /
                PREFIX_ESTIMATE_HALF_LIFE);
    }

    /// Upper confidence bound: mean + sqrt(ln(20) / (2 * weight)).
    pub fn upper(self: *const PrefixEstimate, generated: u32) f64 {
        const w = self.weightAt(generated);
        return @min(self.mean + @sqrt(@log(20.0) / (2.0 * w)), 1.0);
    }

    pub fn observe(self: *PrefixEstimate, value: f64, generated: u32) void {
        self.observeWeighted(value, 1.0, generated);
    }

    pub fn observeWeighted(self: *PrefixEstimate, value: f64, sample_weight: f64, generated: u32) void {
        std.debug.assert(std.math.isFinite(value) and value >= 0.0 and value <= 1.0);
        std.debug.assert(std.math.isFinite(sample_weight) and sample_weight >= 0.0 and sample_weight <= 1.0);
        if (sample_weight <= 1e-6) return;
        self.weight = @min(self.weightAt(generated) + sample_weight, PREFIX_ESTIMATE_MAX_WEIGHT);
        self.mean += sample_weight * (value - self.mean) / self.weight;
        self.observed_at = generated;
    }
};

/// Conditional per-step acceptance of the learned proposal program.
/// Prefix survival at depth d is the cumulative product of step probabilities
/// 0..=d, keeping unobserved deeper prefixes proportional to shallower ones.
pub const AcceptanceProfile = struct {
    steps: [MAX_DEPTH]PrefixEstimate = undefined,
    len: usize = 0,
    rounds: u64 = 0,

    /// token_capacity must be >= 2 and <= MAX_DEPTH + 1.
    pub fn new(token_capacity: usize) AcceptanceProfile {
        std.debug.assert(token_capacity >= 2 and token_capacity <= MAX_DEPTH + 1);
        var p = AcceptanceProfile{ .len = token_capacity - 1 };
        for (p.steps[0..p.len]) |*s| s.* = PrefixEstimate.new(0.5, 0);
        return p;
    }

    /// Start estimates from the cumulative prefix survival earlier requests
    /// observed (`population` is token_capacity - 1 cumulative probabilities).
    pub fn seeded(token_capacity: usize, population: []const f32) AcceptanceProfile {
        var p = AcceptanceProfile.new(token_capacity);
        var prev: f64 = 1.0;
        for (p.steps[0..p.len], population[0..p.len]) |*est, mean| {
            const target = std.math.clamp(@as(f64, mean), 0.0, prev);
            const conditional = if (prev > 1e-6) std.math.clamp(target / prev, 0.0, 1.0) else 0.0;
            est.* = PrefixEstimate.new(conditional, 0);
            prev = target;
        }
        return p;
    }

    /// Depth zero is the first draft after the pending target token.
    pub fn prefixProbability(self: *const AcceptanceProfile, depth: usize) ?f64 {
        if (depth >= self.len) return null;
        var buf: [MAX_DEPTH]f64 = undefined;
        const c = self.curveInto(0, false, &buf);
        return c[depth];
    }

    /// Prefix survival curve into `out`; returns the populated slice (len steps).
    pub fn curveInto(self: *const AcceptanceProfile, generated: u32, optimistic: bool, out: *[MAX_DEPTH]f64) []const f64 {
        var survival: f64 = 1.0;
        var cond_cap: f64 = 1.0;
        for (self.steps[0..self.len], 0..) |step, i| {
            const mean = std.math.clamp(step.mean, 0.0, 1.0);
            const conditional = if (optimistic) blk: {
                // Bound deeper optimistic conditionals by shallower UCBs while
                // flooring at the conditional mean so optimistic survival never
                // drops below mean survival.
                cond_cap = @min(cond_cap, step.upper(generated));
                break :blk @max(cond_cap, mean);
            } else mean;
            survival *= conditional;
            out[i] = survival;
        }
        return out[0..self.len];
    }

    /// Expected tokens a `width`-draft round emits: 1 + sum of prefix survival.
    pub fn expectedTokens(self: *const AcceptanceProfile, width: usize) f64 {
        if (width == 0) return 0;
        var buf: [MAX_DEPTH]f64 = undefined;
        const c = self.curveInto(0, false, &buf);
        const n = @min(width - 1, self.len);
        var sum: f64 = 1.0;
        for (c[0..n]) |p| sum += p;
        return sum;
    }

    /// Information (effective observation weight) at `depth` and `generated`.
    pub fn information(self: *const AcceptanceProfile, depth: usize, generated: u32) f64 {
        return self.steps[depth].weightAt(generated);
    }

    /// Fold one verify round into the profile. `survival` optionally carries
    /// observed prefix probabilities; rejection falsifies every longer offered
    /// prefix and termination censors its suffix.
    pub fn observe(self: *AcceptanceProfile, generated: u32, offered: usize, accepted: usize, rejected: bool, survival: ?[]const f32) void {
        std.debug.assert(accepted <= offered and offered <= self.len);
        if (offered == 0) return;
        const observed = if (rejected) offered else accepted;
        var prev: f64 = 1.0;
        for (0..observed) |depth| {
            const value: f64 = if (survival) |s| s[depth] else @floatFromInt(@intFromBool(depth < accepted));
            const sample_weight = std.math.clamp(prev, 0.0, 1.0);
            if (sample_weight > 1e-6) {
                const conditional = std.math.clamp(value / sample_weight, 0.0, 1.0);
                self.steps[depth].observeWeighted(conditional, sample_weight, generated);
            }
            prev = std.math.clamp(value, 0.0, prev);
        }
        self.rounds +|= 1;
    }
};

/// A measured speculative graph shape: one captured B×W round.
pub const RoundShape = struct {
    batch: usize,
    drafts: usize,
    width: usize,
    tokens: usize, // packed rows per round
    nanos: u64,
};

/// Duration-table key (upstream cost.Key, speculative entries only).
pub const Key = struct {
    drafts: usize = 0,
    batch: usize = 0,
    tokens: usize = 0,
    prefill: usize = 0,
    packed_rows: usize = 0,
};

/// Enforces monotonic non-decreasing durations per batch, ordered by
/// (tokens, packed, prefill, drafts) via backward-min clamping across measured
/// entries satisfying the work dominance order. Unmeasured (0) entries stay 0.
/// `keys`/`nanos` describe one measured entry per index.
pub fn enforceMonotonicDurations(keys: []const Key, nanos: []u64, batch_of: []const usize) void {
    const n = keys.len;
    var order: [MAX_SHAPES]usize = undefined;
    if (n > MAX_SHAPES) return;
    for (0..n) |i| order[i] = i;
    std.mem.sort(usize, order[0..n], OrderCtx{ .keys = keys, .batch_of = batch_of }, orderLess);
    for (0..n) |pos| {
        const i = order[pos];
        if (nanos[i] == 0) continue;
        var upper = nanos[i];
        for (order[pos + 1 .. n]) |j| {
            if (batch_of[j] != batch_of[i] or nanos[j] == 0) continue;
            const a = keys[i];
            const b = keys[j];
            if (a.tokens <= b.tokens and a.packed_rows <= b.packed_rows and a.prefill <= b.prefill)
                upper = @min(upper, nanos[j]);
        }
        nanos[i] = upper;
    }
}

const OrderCtx = struct { keys: []const Key, batch_of: []const usize };
fn orderLess(ctx: OrderCtx, a: usize, b: usize) bool {
    if (ctx.batch_of[a] != ctx.batch_of[b]) return ctx.batch_of[a] < ctx.batch_of[b];
    const ka = ctx.keys[a];
    const kb = ctx.keys[b];
    if (ka.tokens != kb.tokens) return ka.tokens < kb.tokens;
    if (ka.packed_rows != kb.packed_rows) return ka.packed_rows < kb.packed_rows;
    if (ka.prefill != kb.prefill) return ka.prefill < kb.prefill;
    return ka.drafts < kb.drafts;
}

/// The packed-round duration model: measured speculative rounds per (bin,
/// batch, width), with covering fills and backward-min clamping.
pub const CostTable = struct {
    keys: [MAX_SHAPES]Key = undefined,
    nanos: [2][MAX_SHAPES]u64 = @splat(@splat(0)),
    count: usize = 0,
    packed_ns: [2][MAX_BATCH + 1][MAX_WIDTH + 1]u64 = @splat(@splat(@splat(0))),
    has_deep: bool = false,

    fn binIndex(self: *const CostTable, bin: usize) usize {
        return if (bin > 0 and self.has_deep) 1 else 0;
    }

    /// Record a measured `nanos` round for `key` in context `bin` (min merge).
    pub fn observe(self: *CostTable, key: Key, bin: usize, ns: u64) void {
        const b: usize = @min(bin, 1);
        var slot: ?usize = null;
        for (self.keys[0..self.count], 0..) |k, i| {
            if (std.meta.eql(k, key)) {
                slot = i;
                break;
            }
        }
        const i = slot orelse blk: {
            if (self.count >= MAX_SHAPES) return;
            self.keys[self.count] = key;
            self.count += 1;
            break :blk self.count - 1;
        };
        const cur = self.nanos[b][i];
        self.nanos[b][i] = if (cur == 0 or ns < cur) ns else cur;
        if (b == 1) self.has_deep = true;
        self.refreshPacked(b);
    }

    /// Rebuild one bin's packed table: clamp entries per batch, then let every
    /// measured (batch, drafts, tokens, packed) shape cover widths up to
    /// min(drafts+1, tokens, packed).
    fn refreshPacked(self: *CostTable, b: usize) void {
        self.packed_ns[b] = @splat(@splat(0));
        var batch_of: [MAX_SHAPES]usize = undefined;
        var vals: [MAX_SHAPES]u64 = undefined;
        for (self.keys[0..self.count], 0..) |k, i| {
            batch_of[i] = k.batch;
            vals[i] = self.nanos[b][i];
        }
        enforceMonotonicDurations(self.keys[0..self.count], vals[0..self.count], batch_of[0..self.count]);
        for (self.keys[0..self.count], 0..) |k, i| {
            const ns = vals[i];
            if (k.packed_rows == 0 or ns == 0 or k.batch > MAX_BATCH) continue;
            const maximum = @min(@min(k.drafts + 1, k.tokens), k.packed_rows);
            var w: usize = 1;
            while (w <= maximum and w <= MAX_WIDTH) : (w += 1) {
                const cell = &self.packed_ns[b][k.batch][w];
                cell.* = if (cell.* == 0 or ns < cell.*) ns else cell.*;
            }
        }
    }

    /// Minimum measured round time covering (bin, batch, width); 0 = unmeasured.
    pub fn packedRoundDuration(self: *const CostTable, bin: usize, batch: usize, width: usize) u64 {
        if (batch > MAX_BATCH or width > MAX_WIDTH) return 0;
        return self.packed_ns[self.binIndex(bin)][batch][width];
    }

    /// Exact-key speculative duration: the full `batch` x `tokens` graph.
    pub fn speculativeDuration(self: *const CostTable, bin: usize, batch: usize, tokens: usize) ?u64 {
        const want = Key{ .drafts = tokens -| 1, .batch = batch, .tokens = tokens, .prefill = 0, .packed_rows = batch * tokens };
        const b: usize = @min(bin, 1);
        for (self.keys[0..self.count], 0..) |k, i| {
            if (std.meta.eql(k, want)) {
                const ns = self.nanos[b][i];
                return if (ns == 0) null else ns;
            }
        }
        return null;
    }

    /// Every measured speculative shape in `bin` (upstream packed_round_shapes).
    pub fn packedRoundShapes(self: *const CostTable, bin: usize, out: *[MAX_SHAPES]RoundShape) []const RoundShape {
        const b: usize = @min(bin, 1);
        var n: usize = 0;
        for (self.keys[0..self.count], 0..) |k, i| {
            const ns = self.nanos[b][i];
            if (k.packed_rows == 0 or ns == 0 or n >= MAX_SHAPES) continue;
            out[n] = .{ .batch = k.batch, .drafts = k.drafts, .width = k.tokens, .tokens = k.packed_rows, .nanos = ns };
            n += 1;
        }
        return out[0..n];
    }
};

/// Adaptive verification exponent for a physical round batch capacity.
/// `by_batch` is an ascending {max_batch, alpha} schedule; absent it, `alpha`.
pub fn alphaForBatch(default_alpha: f64, by_batch: []const [2]f64, batch: usize) f64 {
    if (by_batch.len == 0) return default_alpha;
    for (by_batch) |entry| {
        if (@as(f64, @floatFromInt(batch)) <= entry[0]) return entry[1];
    }
    return by_batch[by_batch.len - 1][1];
}

/// Expected emitted tokens for an effective width under a mean cumulative
/// prefix (`prefix[0] = 1`, `prefix[d] = 1 + mean survival sum to depth d`).
/// Linear interpolation between integer draft counts, as upstream expected_at.
pub fn expectedAt(prefix: []const f64, max_drafts: usize, eff_width: f64) f64 {
    if (eff_width <= 1.0 or prefix.len == 0) return 1.0;
    const drafts = eff_width - 1.0;
    const full = @min(@as(usize, @intFromFloat(@floor(drafts))), max_drafts);
    const frac = std.math.clamp(drafts - @as(f64, @floatFromInt(full)), 0.0, 1.0);
    if (full < max_drafts and frac > 0.0 and full + 1 < prefix.len) {
        return prefix[full] + frac * (prefix[full + 1] - prefix[full]);
    }
    return prefix[@min(full, prefix.len - 1)];
}

/// One bucket of the speculative graph catalog: a batch capacity and the
/// widths that batch offers.
pub const CatalogBucket = struct {
    batch: usize,
    widths: []const usize,
};

/// Maps a batch capacity to its mean cumulative prefix curve (the scheduler's
/// alpha-indexed mean_prefixes). Returns an empty slice when unavailable.
pub const PrefixMap = struct {
    ctx: *const anyopaque,
    get: *const fn (ctx: *const anyopaque, batch: usize) []const f64,
};

pub const RoundChoice = struct {
    batch: usize,
    width: usize,
    rate: f64,     // served lanes x mean expected tokens per ms
    served: usize, // min(active streams, batch) — the occupancy guard
    per_lane: f64,
};

/// Occupancy-guarded bucket scoring (upstream best_decode_rate).
///
/// Every measured packed shape bids `served * mean_out / ms` where
/// `served = min(n_streams, shape.batch)` — an under-filled bucket can never
/// outbid a properly sized one at low concurrency, because padded rows add
/// round time without adding served lanes. `eff_width` additionally caps a
/// lane's effective draft width by packed rows per *served* lane. With no
/// measured packed shapes, the fallback prices exact (batch, width) catalog
/// graphs through `costs.speculativeDuration`.
pub fn bestRoundCost(
    shapes: []const RoundShape,
    catalog: []const CatalogBucket,
    costs: ?*const CostTable,
    spec_bin: usize,
    request_slots: usize,
    n_streams: usize,
    decoder_rems: []const usize,
    prefixes: PrefixMap,
    max_drafts: usize,
) ?RoundChoice {
    if (decoder_rems.len == 0 or n_streams == 0) return null;
    var best: ?RoundChoice = null;
    if (shapes.len > 0) {
        for (shapes) |shape| {
            if (shape.nanos == 0 or shape.batch > request_slots or
                shape.batch > MAX_BATCH or shape.width > MAX_WIDTH) continue;
            if (!catalogHasWidth(catalog, shape.batch, shape.width)) continue;
            const served = @min(n_streams, shape.batch);
            const max_per_lane = @min(shape.drafts + 1, shape.width);
            const packed_per_lane: f64 = if (shape.tokens > 0)
                @as(f64, @floatFromInt(shape.tokens)) / @as(f64, @floatFromInt(served))
            else
                @floatFromInt(max_per_lane);
            const eff_width = @max(@min(@as(f64, @floatFromInt(max_per_lane)), packed_per_lane), 1.0);
            const per_lane = expectedAt(prefixes.get(prefixes.ctx, shape.batch), max_drafts, eff_width);
            const rate = rateFor(served, per_lane, decoder_rems, shape.nanos);
            if (rate > 0 and (best == null or rate > best.?.rate)) {
                best = .{ .batch = shape.batch, .width = shape.width, .rate = rate, .served = served, .per_lane = per_lane };
            }
        }
    } else if (costs) |ct| {
        for (catalog) |bucket| {
            if (bucket.batch > request_slots or bucket.batch > MAX_BATCH) continue;
            for (bucket.widths) |width| {
                if (width > MAX_WIDTH) continue;
                const ns = ct.speculativeDuration(spec_bin, bucket.batch, width) orelse continue;
                const served = @min(n_streams, bucket.batch);
                const per_lane = expectedAt(prefixes.get(prefixes.ctx, bucket.batch), max_drafts, @floatFromInt(width));
                const rate = rateFor(served, per_lane, decoder_rems, ns);
                if (rate > 0 and (best == null or rate > best.?.rate)) {
                    best = .{ .batch = bucket.batch, .width = width, .rate = rate, .served = served, .per_lane = per_lane };
                }
            }
        }
    }
    return best;
}

fn catalogHasWidth(catalog: []const CatalogBucket, batch: usize, width: usize) bool {
    for (catalog) |bucket| {
        if (bucket.batch != batch) continue;
        for (bucket.widths) |w| if (w == width) return true;
        return false;
    }
    return false;
}

fn rateFor(served: usize, per_lane: f64, decoder_rems: []const usize, nanos: u64) f64 {
    if (nanos == 0 or served == 0) return 0;
    var sum: f64 = 0;
    for (decoder_rems) |rem| {
        sum += @max(@min(per_lane, @as(f64, @floatFromInt(rem))), 1.0);
    }
    const mean_out = sum / @as(f64, @floatFromInt(decoder_rems.len));
    return @as(f64, @floatFromInt(served)) * mean_out / (@as(f64, @floatFromInt(nanos)) / 1e6);
}

/// Per-request admission rate (upstream value.decode): this lane's expected
/// tokens for `width` under its own survival `curve` over the whole packed
/// round's measured duration.
pub fn laneRate(curve: []const f64, width: usize, nanos: u64) f64 {
    if (nanos == 0 or width == 0) return 0;
    const expected = forecastTokens(curve, width);
    return expected / (@as(f64, @floatFromInt(nanos)) / 1e6);
}

/// Expected tokens for `tokens` width on a survival curve (upstream
/// forecast_tokens).
pub fn forecastTokens(curve: []const f64, tokens: usize) f64 {
    if (tokens == 0) return 0;
    var sum: f64 = 1.0;
    for (curve[0..@min(tokens - 1, curve.len)]) |p| sum += p;
    return sum;
}

// --- tests ---

fn testPrefix(ctx: *const anyopaque, batch: usize) []const f64 {
    _ = batch;
    const p: *const [MAX_DEPTH + 1]f64 = @ptrCast(@alignCast(ctx));
    return p[0..];
}

fn geometricPrefix(alpha: f64, out: *[MAX_DEPTH + 1]f64) []const f64 {
    var acc: f64 = 1.0;
    var s: f64 = alpha;
    out[0] = acc;
    for (1..MAX_DEPTH + 1) |d| {
        acc += s;
        out[d] = acc;
        s *= alpha;
    }
    return out[0..];
}

test "context bin splits at the deep-context threshold" {
    try std.testing.expectEqual(@as(usize, 0), specContextBinForPos(65_535));
    try std.testing.expectEqual(@as(usize, 1), specContextBinForPos(65_536));
    try std.testing.expectEqual(@as(usize, 1), specContextBinForPos(262_144));
}

test "backward-min clamp keeps a wider shape from underpricing a narrower one" {
    var keys = [_]Key{
        .{ .batch = 1, .tokens = 8, .packed_rows = 8, .drafts = 7 },
        .{ .batch = 1, .tokens = 16, .packed_rows = 16, .drafts = 15 },
        .{ .batch = 4, .tokens = 8, .packed_rows = 32, .drafts = 7 },
    };
    var nanos = [_]u64{ 9_000_000, 5_000_000, 7_000_000 };
    var batches = [_]usize{ 1, 1, 4 };
    enforceMonotonicDurations(&keys, &nanos, &batches);
    // b1_w8 is dominated by measured b1_w16 (more work, less time) -> clamps to 5ms.
    try std.testing.expectEqual(@as(u64, 5_000_000), nanos[0]);
    try std.testing.expectEqual(@as(u64, 5_000_000), nanos[1]);
    // A different batch group is untouched by batch-1 measurements.
    try std.testing.expectEqual(@as(u64, 7_000_000), nanos[2]);
}

test "unmeasured entries survive clamping" {
    var keys = [_]Key{
        .{ .batch = 1, .tokens = 8, .packed_rows = 8 },
        .{ .batch = 1, .tokens = 16, .packed_rows = 16 },
    };
    var nanos = [_]u64{ 0, 5_000_000 };
    var batches = [_]usize{ 1, 1 };
    enforceMonotonicDurations(&keys, &nanos, &batches);
    try std.testing.expectEqual(@as(u64, 0), nanos[0]);
    try std.testing.expectEqual(@as(u64, 5_000_000), nanos[1]);
}

test "a measured packed shape covers every width up to its capacity" {
    var ct = CostTable{};
    ct.observe(.{ .batch = 4, .drafts = 7, .tokens = 8, .packed_rows = 32 }, 0, 8_000_000);
    for (1..9) |w| {
        try std.testing.expectEqual(@as(u64, 8_000_000), ct.packedRoundDuration(0, 4, w));
    }
    try std.testing.expectEqual(@as(u64, 0), ct.packedRoundDuration(0, 4, 9));
    try std.testing.expectEqual(@as(u64, 0), ct.packedRoundDuration(0, 1, 8));
    // Min-merge: a slower re-observation never raises the table.
    ct.observe(.{ .batch = 4, .drafts = 7, .tokens = 8, .packed_rows = 32 }, 0, 20_000_000);
    try std.testing.expectEqual(@as(u64, 8_000_000), ct.packedRoundDuration(0, 4, 8));
}

test "bins isolate deep-context measurements" {
    var ct = CostTable{};
    ct.observe(.{ .batch = 1, .drafts = 7, .tokens = 8, .packed_rows = 8 }, 0, 5_000_000);
    ct.observe(.{ .batch = 1, .drafts = 7, .tokens = 8, .packed_rows = 8 }, 1, 9_000_000);
    try std.testing.expectEqual(@as(u64, 5_000_000), ct.packedRoundDuration(0, 1, 8));
    try std.testing.expectEqual(@as(u64, 9_000_000), ct.packedRoundDuration(1, 1, 8));
}

test "occupancy guard: an under-filled b4_w8 cannot outbid b1_w8 at C=1" {
    // The failure hyperflare c8566a6c fixed: b4_w8's clamped estimate must not
    // hijack single-stream rounds. b4_w8 costs more wall time per round, so at
    // one active stream its bid collapses to served=1 lane over 8ms.
    var ct = CostTable{};
    ct.observe(.{ .batch = 1, .drafts = 7, .tokens = 8, .packed_rows = 8 }, 0, 5_000_000);
    ct.observe(.{ .batch = 4, .drafts = 7, .tokens = 8, .packed_rows = 32 }, 0, 8_000_000);
    var shapes_buf: [MAX_SHAPES]RoundShape = undefined;
    const shapes = ct.packedRoundShapes(0, &shapes_buf);

    const widths = [_]usize{8};
    const catalog = [_]CatalogBucket{
        .{ .batch = 1, .widths = &widths },
        .{ .batch = 4, .widths = &widths },
    };
    var prefix_buf: [MAX_DEPTH + 1]f64 = undefined;
    _ = geometricPrefix(0.8, &prefix_buf);
    const prefixes = PrefixMap{ .ctx = &prefix_buf, .get = testPrefix };
    const rems = [_]usize{64};

    // C=1: the b1 bucket wins; b4's served=1 rate is 1*per_lane/8ms vs 1*per_lane/5ms.
    const c1 = bestRoundCost(shapes, &catalog, null, 0, 64, 1, &rems, prefixes, 32).?;
    try std.testing.expectEqual(@as(usize, 1), c1.batch);
    try std.testing.expectEqual(@as(usize, 1), c1.served);
    // C=4: b4_w8 wins — four real lanes share the 8ms round (rate 4x/8 > 1x/5).
    const c4 = bestRoundCost(shapes, &catalog, null, 0, 64, 4, &rems, prefixes, 32).?;
    try std.testing.expectEqual(@as(usize, 4), c4.batch);
    try std.testing.expectEqual(@as(usize, 4), c4.served);
    // Without the guard (served = batch), b4_w8's rate would be 4/8ms = 0.5
    // vs b1's 1/5ms = 0.2 — the exact inversion the fix prevents at C=1.
    try std.testing.expect(c1.rate < 4 * c1.per_lane / (8_000_000.0 / 1e6));
}

test "padded rows shrink a lane's effective width" {
    // b4_w8 captured at packed=16 tokens: four served lanes share 16 rows ->
    // packed_per_lane = 4 caps eff_width below the bucket's width of 8.
    var prefix_buf: [MAX_DEPTH + 1]f64 = undefined;
    _ = geometricPrefix(0.9, &prefix_buf);
    const prefixes = PrefixMap{ .ctx = &prefix_buf, .get = testPrefix };
    const widths = [_]usize{8};
    const catalog = [_]CatalogBucket{.{ .batch = 4, .widths = &widths }};
    const shapes = [_]RoundShape{.{ .batch = 4, .drafts = 7, .width = 8, .tokens = 16, .nanos = 8_000_000 }};
    const rems = [_]usize{64};
    const c = bestRoundCost(&shapes, &catalog, null, 0, 64, 4, &rems, prefixes, 32).?;
    try std.testing.expectApproxEqAbs(expectedAt(prefixes.get(prefixes.ctx, 4), 32, 4.0), c.per_lane, 1e-12);
    try std.testing.expect(c.per_lane < expectedAt(prefixes.get(prefixes.ctx, 4), 32, 8.0));
}

test "catalog fallback prices exact graphs when nothing packed is measured" {
    var ct = CostTable{};
    ct.observe(.{ .batch = 2, .drafts = 7, .tokens = 8, .packed_rows = 16 }, 0, 6_000_000);
    var empty: [0]RoundShape = .{};
    const widths = [_]usize{8};
    const catalog = [_]CatalogBucket{.{ .batch = 2, .widths = &widths }};
    var prefix_buf: [MAX_DEPTH + 1]f64 = undefined;
    _ = geometricPrefix(0.8, &prefix_buf);
    const prefixes = PrefixMap{ .ctx = &prefix_buf, .get = testPrefix };
    const rems = [_]usize{64};
    const c = bestRoundCost(empty[0..], &catalog, &ct, 0, 64, 1, &rems, prefixes, 32).?;
    try std.testing.expectEqual(@as(usize, 2), c.batch);
    try std.testing.expectEqual(@as(usize, 8), c.width);
}

test "catalog fallback rejects a bucket above request_slots" {
    var ct = CostTable{};
    ct.observe(.{ .batch = 2, .drafts = 7, .tokens = 8, .packed_rows = 16 }, 0, 6_000_000);
    var empty: [0]RoundShape = .{};
    const widths = [_]usize{8};
    const catalog = [_]CatalogBucket{.{ .batch = 2, .widths = &widths }};
    var prefix_buf: [MAX_DEPTH + 1]f64 = undefined;
    _ = geometricPrefix(0.8, &prefix_buf);
    const prefixes = PrefixMap{ .ctx = &prefix_buf, .get = testPrefix };
    const rems = [_]usize{64};
    // The packed branch refuses batch=2 at request_slots=1; the catalog
    // fallback must refuse it too instead of selecting the only candidate.
    try std.testing.expect(bestRoundCost(empty[0..], &catalog, &ct, 0, 1, 1, &rems, prefixes, 32) == null);
}

test "expectedAt interpolates between draft counts" {
    var buf: [MAX_DEPTH + 1]f64 = undefined;
    const prefix = geometricPrefix(0.5, &buf);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), expectedAt(prefix, 32, 1.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), expectedAt(prefix, 32, 2.0), 1e-12);
    // drafts = 1.5: prefix[1] + 0.5 * (prefix[2] - prefix[1]) = 1.5 + 0.125.
    try std.testing.expectApproxEqAbs(@as(f64, 1.625), expectedAt(prefix, 32, 2.5), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), expectedAt(prefix, 32, 0.5), 1e-12);
}

test "alpha_for_batch follows the ascending batch schedule" {
    const sched = [_][2]f64{ .{ 8, 0.8 }, .{ 16, 0.55 } };
    try std.testing.expectApproxEqAbs(@as(f64, 0.8), alphaForBatch(0.9, &sched, 4), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8), alphaForBatch(0.9, &sched, 8), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.55), alphaForBatch(0.9, &sched, 16), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.55), alphaForBatch(0.9, &sched, 64), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.9), alphaForBatch(0.9, &.{}, 4), 1e-12);
}

test "acceptance profile: expected tokens follow the survival curve" {
    var p = AcceptanceProfile.new(8);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), p.expectedTokens(1), 1e-12);
    // Geometric 0.5 prior: 1 + 0.5 + 0.25 + 0.125 = 1.875 at width 4.
    try std.testing.expectApproxEqAbs(@as(f64, 1.875), p.expectedTokens(4), 1e-12);
    try std.testing.expect(p.prefixProbability(7) == null);
}

test "seeded profile replaces the geometric prior" {
    const population = [_]f32{ 0.9, 0.5, 0.25, 0.0625, 0.03125, 0.015625, 0.0078125 };
    const s = AcceptanceProfile.seeded(8, &population);
    for (0..7) |d| {
        try std.testing.expectApproxEqAbs(@as(f64, population[d]), s.prefixProbability(d).?, 1e-12);
    }
}

test "rejection censors deeper prefixes; survival feedback respects censoring" {
    var p = AcceptanceProfile.new(8);
    p.observe(0, 7, 1, true, null); // depth 0 accepted, depths 1..6 falsified
    try std.testing.expect(p.prefixProbability(0).? > 0.5);
    try std.testing.expect(p.prefixProbability(1).? < 0.5);
    const survival = [_]f32{ 0.8, 0.4, 0.2, 0.1, 0.05, 0.025, 0.01 };
    var q = AcceptanceProfile.new(8);
    q.observe(0, 7, 0, true, &survival);
    var prev: f64 = 1.0;
    var expected_prefix: f64 = 1.0;
    for (0..7) |d| {
        const s: f64 = survival[d];
        const expected_step = (2.0 * 0.5 + prev * (s / prev)) / (2.0 + prev);
        expected_prefix *= expected_step;
        try std.testing.expectApproxEqAbs(expected_prefix, q.prefixProbability(d).?, 1e-12);
        prev = s;
    }
}

test "optimistic curve never drops below the mean curve" {
    for ([_]u32{ 16, 40 }) |rejections| {
        var p = AcceptanceProfile.new(16);
        for (0..rejections) |g| p.observe(@intCast(g), 1, 0, true, null);
        var mbuf: [MAX_DEPTH]f64 = undefined;
        var ubuf: [MAX_DEPTH]f64 = undefined;
        const mean = p.curveInto(@intCast(rejections), false, &mbuf);
        const ucb = p.curveInto(@intCast(rejections), true, &ubuf);
        for (0..mean.len) |d| try std.testing.expect(ucb[d] >= mean[d]);
    }
}

test "laneRate prices one stream over the whole round" {
    const curve = [_]f64{ 0.8, 0.5, 0.3 };
    // width 4: 1 + 0.8 + 0.5 + 0.3 = 2.6 expected over 5 ms.
    try std.testing.expectApproxEqAbs(@as(f64, 0.52), laneRate(&curve, 4, 5_000_000), 1e-12);
    try std.testing.expectEqual(@as(f64, 0), laneRate(&curve, 4, 0));
    try std.testing.expectEqual(@as(f64, 0), laneRate(&curve, 0, 5_000_000));
}
