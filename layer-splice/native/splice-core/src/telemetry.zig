// telemetry.zig — Pillar A: Microsecond Telemetry Tap for Splice Metacontroller Head.
//
// Extracts a fixed-size, C-ABI-compatible 32-float feature vector (`MetaFeatures`)
// from live LSP1 inference signals (logits/gaps, SIMD residual norms/deltas,
// token repetition/loops, draft acceptance EMAs) and engine/hardware signals
// (per-stage EMA + p95 latency ring buffers, queue depth, contention, KV occupancy).
//
// Hot-path contract: zero heap allocations, < 10 us/step total extraction overhead.
const std = @import("std");

pub const FEATURE_DIM: usize = 32;
pub const TOP_K: usize = 16;
/// Verify-gap (top1-top2 logit margin) below which the argmax is fragile
/// — the live proxy for parity/divergence risk (trace slot 7).
pub const PARITY_RISK_GAP: f32 = 0.5;
pub const TOKEN_RING_CAP: usize = 64;
pub const LAT_RING_CAP: usize = 32;

/// Stage identifiers matching Splice composable execution stages.
pub const StageId = enum(u8) {
    draft = 0,
    verify = 1,
    prefill = 2,
    shared_expert = 3,
    routed_experts = 4,

    pub const COUNT: usize = 5;
};

/// C-ABI flat f32 feature vector (128 bytes = 2 cache lines).
/// Byte-identical to `[FEATURE_DIM]f32` (little-endian) for Pillar D's
/// binary weight loader and trace logger (`struct.unpack('<32f', ...)`).
pub const MetaFeatures = extern struct {
    // --- Model / inference signals (0..15) ---
    top1_prob: f32 = 0.0, // 0: estimated P(top1) in [0, 1]
    logit_margin: f32 = 0.0, // 1: top1 - top2 logit gap
    logit_margin_ema: f32 = 0.0, // 2: fast EMA of logit_margin
    topk_entropy: f32 = 0.0, // 3: O(K) approximate Shannon entropy (nats)
    residual_l2_norm: f32 = 0.0, // 4: ||h_l||_2 via @Vector SIMD
    residual_rel_delta: f32 = 0.0, // 5: ||h_l - h_{l-1}||_2 / (||h_{l-1}||_2 + eps)
    ngram_repeat_score: f32 = 0.0, // 6: rolling n-gram repetition score in [0, 1]
    token_loop_count: f32 = 0.0, // 7: consecutive periodic token-loop count
    accept_rate_fast: f32 = 0.5, // 8: 4-round EMA draft acceptance rate (alpha=0.4)
    accept_rate_slow: f32 = 0.5, // 9: 16-round EMA draft acceptance rate (alpha=2/17)
    mean_accepted_len: f32 = 0.0, // 10: rolling EMA of accepted draft tokens m
    full_accept_streak: f32 = 0.0, // 11: consecutive rounds with m == k (k > 0)
    full_reject_streak: f32 = 0.0, // 12: consecutive rounds with m == 0 (k > 0)
    anchor_hit_ema: f32 = 0.5, // 13: EMA of optimistic prefetch anchor hits
    current_k: f32 = 0.0, // 14: active draft depth K (0..12)
    spec_active: f32 = 0.0, // 15: 1.0 if speculative mode active, 0.0 monolith

    // --- Engine / hardware signals (16..31) ---
    lat_draft_ema_ms: f32 = 0.0, // 16: draft stage wall latency EMA (ms)
    lat_draft_p95_ms: f32 = 0.0, // 17: draft stage p95 latency (ms)
    lat_verify_ema_ms: f32 = 0.0, // 18: target verify/decode wall latency EMA (ms)
    lat_verify_p95_ms: f32 = 0.0, // 19: target verify/decode p95 latency (ms)
    lat_prefill_ema_ms: f32 = 0.0, // 20: prefill stage wall latency EMA (ms)
    lat_shared_expert_ema_ms: f32 = 0.0, // 21: shared_expert stage latency EMA (ms)
    lat_routed_experts_ema_ms: f32 = 0.0, // 22: routed_experts stage latency EMA (ms)
    lat_stage_spike_ratio: f32 = 1.0, // 23: max_stage(last / baseline_p50)
    queue_depth: f32 = 0.0, // 24: live pending request / worker queue depth
    contention_ratio: f32 = 1.0, // 25: live contention ratio (lat_last / lat_p50)
    vram_pressure: f32 = 0.0, // 26: [0, 1] VRAM occupancy / pressure ratio
    context_pos: f32 = 0.0, // 27: current sequence position (prompt + decode)
    kv_occupancy_ratio: f32 = 0.0, // 28: context_pos / max_context_len in [0, 1]
    step_tok_per_s_ema: f32 = 0.0, // 29: rolling net emitted tok/s EMA
    round_overhead_ratio: f32 = 0.0, // 30: draft_ms / (verify_ms + eps)
    alt_route_lat_ratio: f32 = 1.0, // 31: primary_ema_ms / (alt_ema_ms + eps)

    pub fn asVector(self: *const MetaFeatures) *const [FEATURE_DIM]f32 {
        return @ptrCast(self);
    }

    pub fn asSlice(self: *const MetaFeatures) []const f32 {
        return self.asVector()[0..];
    }

    pub fn fromVector(v: [FEATURE_DIM]f32) MetaFeatures {
        return std.mem.bytesToValue(MetaFeatures, std.mem.asBytes(&v));
    }

    /// Project the 32-dim telemetry vector onto Pillar D's canonical 8-float
    /// trace/SPLM feature layout (`docs/metacontroller-formats.md` / `trace.zig`):
    ///   [0] ctx_len_norm     context_pos / 8192
    ///   [1] draft_k          width offered in the previous round
    ///   [2] accept_rate      fast EMA acceptance rate
    ///   [3] margin_mean      EMA top1-top2 logit margin
    ///   [4] entropy          top-K entropy estimate
    ///   [5] load             engine load / contention factor in [0, 1]
    ///   [6] drift_ratio      fast/slow latency EMA
    ///   [7] parity_risk_ema  low-margin EMA
    pub fn toTraceFeatures(self: *const MetaFeatures, drift_ratio: f32, parity_risk_ema: f32) [8]f32 {
        const cont_load = std.math.clamp((self.contention_ratio - 1.0) * 0.5, 0.0, 1.0);
        const load = std.math.clamp(@max(cont_load, self.vram_pressure), 0.0, 1.0);
        return .{
            self.context_pos / 8192.0,
            self.current_k,
            self.accept_rate_fast,
            self.logit_margin_ema,
            self.topk_entropy,
            load,
            drift_ratio,
            parity_risk_ema,
        };
    }
};

comptime {
    std.debug.assert(@sizeOf(MetaFeatures) == FEATURE_DIM * @sizeOf(f32));
}

pub const FEATURE_NAMES: [FEATURE_DIM][]const u8 = .{
    "top1_prob",
    "logit_margin",
    "logit_margin_ema",
    "topk_entropy",
    "residual_l2_norm",
    "residual_rel_delta",
    "ngram_repeat_score",
    "token_loop_count",
    "accept_rate_fast",
    "accept_rate_slow",
    "mean_accepted_len",
    "full_accept_streak",
    "full_reject_streak",
    "anchor_hit_ema",
    "current_k",
    "spec_active",
    "lat_draft_ema_ms",
    "lat_draft_p95_ms",
    "lat_verify_ema_ms",
    "lat_verify_p95_ms",
    "lat_prefill_ema_ms",
    "lat_shared_expert_ema_ms",
    "lat_routed_experts_ema_ms",
    "lat_stage_spike_ratio",
    "queue_depth",
    "contention_ratio",
    "vram_pressure",
    "context_pos",
    "kv_occupancy_ratio",
    "step_tok_per_s_ema",
    "round_overhead_ratio",
    "alt_route_lat_ratio",
};

test "rising finite gaps do not trip the anomaly clamp; invalid verify gaps do" {
    var tap = TelemetryTap.init(8192);
    for (1..17) |i| {
        tap.applyLogitStats(statsFromMargin(@floatFromInt(i)));
        try std.testing.expect(tap.symptoms.anomaly_score < 0.6);
    }
    const prior = tap.features.logit_margin_ema;
    for (0..3) |_| _ = tap.observeVerifyGapsF16(&.{0x7e00}, 0);
    try std.testing.expect(tap.symptoms.anomaly_score > 0.6);
    try std.testing.expectEqual(prior, tap.features.logit_margin_ema);
    tap.applyLogitStats(statsFromMargin(16));
    try std.testing.expect(tap.symptoms.anomaly_score < 0.6);
}

pub const LogitStats = struct {
    top1_prob: f32 = 0.0,
    margin: f32 = 0.0,
    topk_entropy: f32 = 0.0,
};

pub const ResidualStats = struct {
    l2_norm: f32 = 0.0,
    rel_delta: f32 = 0.0,
};

/// Fast IEEE-754 half-precision (u16 bits) -> f32 conversion via native Zig f16.
pub inline fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

/// Fast bfloat16 (u16 bits) -> f32 conversion (shift left 16).
pub inline fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Compute top-1 probability, top1-top2 margin, and top-K approximate entropy (O(K)
/// softmax after single-pass SIMD-accelerated top-K scan) from fp32 logits.
pub fn analyzeLogitsF32(logits: []const f32) LogitStats {
    if (logits.len == 0) return .{};
    if (logits.len == 1) return .{ .top1_prob = 1.0, .margin = 10.0, .topk_entropy = 0.0 };

    const k = @min(TOP_K, logits.len);
    var top: [TOP_K]f32 = @splat(-1e30);
    var min_idx: usize = 0;
    var min_val: f32 = -1e30;

    // Seed with first k elements.
    for (0..k) |i| {
        const v = logits[i];
        top[i] = if (std.math.isFinite(v)) v else -1e30;
    }
    recomputeMin(top[0..k], &min_idx, &min_val);

    // SIMD 8-wide skip loop: 99.9%+ of vocabulary elements are below min_val.
    var i: usize = k;
    const Vec = @Vector(8, f32);
    while (i + 8 <= logits.len) : (i += 8) {
        const chunk: Vec = logits[i..][0..8].*;
        const thresh: Vec = @splat(min_val);
        if (@reduce(.Or, chunk > thresh)) {
            inline for (0..8) |lane| {
                const v = chunk[lane];
                if (v > min_val and std.math.isFinite(v)) {
                    top[min_idx] = v;
                    recomputeMin(top[0..k], &min_idx, &min_val);
                }
            }
        }
    }
    while (i < logits.len) : (i += 1) {
        const v = logits[i];
        if (v > min_val and std.math.isFinite(v)) {
            top[min_idx] = v;
            recomputeMin(top[0..k], &min_idx, &min_val);
        }
    }
    return summarizeTopK(top[0..k]);
}

/// Compute top-1 probability, top1-top2 margin, and top-K approximate entropy from
/// raw fp16 (u16) logits emitted by `FLAG_SEND_LOGITS` on non-verify steps.
pub fn analyzeLogitsF16(bits: []const u16) LogitStats {
    if (bits.len == 0) return .{};
    if (bits.len == 1) return .{ .top1_prob = 1.0, .margin = 10.0, .topk_entropy = 0.0 };

    const k = @min(TOP_K, bits.len);
    var top: [TOP_K]f32 = @splat(-1e30);
    var min_idx: usize = 0;
    var min_val: f32 = -1e30;

    for (0..k) |i| {
        const v = f16BitsToF32(bits[i]);
        top[i] = if (std.math.isFinite(v)) v else -1e30;
    }
    recomputeMin(top[0..k], &min_idx, &min_val);

    var i: usize = k;
    const Vec16 = @Vector(8, f16);
    const Vec32 = @Vector(8, f32);
    while (i + 8 <= bits.len) : (i += 8) {
        const raw: [8]u16 = bits[i..][0..8].*;
        const vh: Vec16 = @bitCast(raw);
        const chunk: Vec32 = @floatCast(vh);
        const thresh: Vec32 = @splat(min_val);
        if (@reduce(.Or, chunk > thresh)) {
            inline for (0..8) |lane| {
                const v = chunk[lane];
                if (v > min_val and std.math.isFinite(v)) {
                    top[min_idx] = v;
                    recomputeMin(top[0..k], &min_idx, &min_val);
                }
            }
        }
    }
    while (i < bits.len) : (i += 1) {
        const v = f16BitsToF32(bits[i]);
        if (v > min_val and std.math.isFinite(v)) {
            top[min_idx] = v;
            recomputeMin(top[0..k], &min_idx, &min_val);
        }
    }
    return summarizeTopK(top[0..k]);
}

/// Convert a pre-computed top1-top2 logit gap (as emitted by `ls_worker_llamacpp`
/// and `worker_mlx` on `VERIFY | SEND_LOGITS`) into calibrated `LogitStats`.
pub fn statsFromMargin(gap: f32) LogitStats {
    const g = if (std.math.isFinite(gap) and gap >= 0.0) gap else 0.0;
    // Two-class softmax lower/upper bound: p1 = sigmoid(g) = 1 / (1 + exp(-g))
    const p1: f32 = if (g > 20.0) 1.0 else 1.0 / (1.0 + @exp(-g));
    const p2: f32 = 1.0 - p1;
    var h: f32 = 0.0;
    if (p1 > 1e-7) h -= p1 * @log(p1);
    if (p2 > 1e-7) h -= p2 * @log(p2);
    return .{
        .top1_prob = p1,
        .margin = g,
        .topk_entropy = h,
    };
}

inline fn recomputeMin(buf: []const f32, min_idx: *usize, min_val: *f32) void {
    var idx: usize = 0;
    var val: f32 = buf[0];
    for (buf[1..], 1..) |v, j| {
        if (v < val) {
            val = v;
            idx = j;
        }
    }
    min_idx.* = idx;
    min_val.* = val;
}

fn summarizeTopK(top: []const f32) LogitStats {
    var t1: f32 = -1e30;
    var t2: f32 = -1e30;
    for (top) |v| {
        if (v > t1) {
            t2 = t1;
            t1 = v;
        } else if (v > t2) {
            t2 = v;
        }
    }
    if (t1 <= -1e29) return .{};
    const margin: f32 = if (t2 > -1e29) @max(0.0, t1 - t2) else 10.0;

    // O(K) softmax + Shannon entropy over the top-K logits.
    var exps: [TOP_K]f32 = undefined;
    var sum_exp: f32 = 0.0;
    for (top, 0..) |v, idx| {
        const d = v - t1;
        const e: f32 = if (d < -40.0) 0.0 else @exp(d);
        exps[idx] = e;
        sum_exp += e;
    }
    if (sum_exp <= 0.0) return .{ .top1_prob = 1.0, .margin = margin, .topk_entropy = 0.0 };
    const inv_sum = 1.0 / sum_exp;
    var entropy: f32 = 0.0;
    for (exps[0..top.len]) |e| {
        const p = e * inv_sum;
        if (p > 1e-7) entropy -= p * @log(p);
    }
    return .{
        .top1_prob = inv_sum, // exp(t1 - t1) / sum_exp = 1 / sum_exp
        .margin = margin,
        .topk_entropy = @max(0.0, entropy),
    };
}

/// Compute residual L2 norm ||cur||_2 and optional relative layer delta
/// ||cur - prev||_2 / (||prev||_2 + eps) in a single SIMD pass over fp32 hidden states.
pub fn computeResidualStatsF32(cur: []const f32, prev: ?[]const f32) ResidualStats {
    const n = cur.len;
    if (n == 0) return .{};
    const Vec = @Vector(8, f32);
    const eps: f32 = 1e-6;

    if (prev) |p| {
        const m = @min(n, p.len);
        var acc_cur0: Vec = @splat(0.0);
        var acc_cur1: Vec = @splat(0.0);
        var acc_prev0: Vec = @splat(0.0);
        var acc_prev1: Vec = @splat(0.0);
        var acc_diff0: Vec = @splat(0.0);
        var acc_diff1: Vec = @splat(0.0);

        var i: usize = 0;
        while (i + 16 <= m) : (i += 16) {
            const c0: Vec = cur[i..][0..8].*;
            const c1: Vec = cur[i + 8 ..][0..8].*;
            const p0: Vec = p[i..][0..8].*;
            const p1: Vec = p[i + 8 ..][0..8].*;
            const d0 = c0 - p0;
            const d1 = c1 - p1;
            acc_cur0 += c0 * c0;
            acc_cur1 += c1 * c1;
            acc_prev0 += p0 * p0;
            acc_prev1 += p1 * p1;
            acc_diff0 += d0 * d0;
            acc_diff1 += d1 * d1;
        }
        while (i + 8 <= m) : (i += 8) {
            const c0: Vec = cur[i..][0..8].*;
            const p0: Vec = p[i..][0..8].*;
            const d0 = c0 - p0;
            acc_cur0 += c0 * c0;
            acc_prev0 += p0 * p0;
            acc_diff0 += d0 * d0;
        }
        var sum_cur: f32 = @reduce(.Add, acc_cur0 + acc_cur1);
        var sum_prev: f32 = @reduce(.Add, acc_prev0 + acc_prev1);
        var sum_diff: f32 = @reduce(.Add, acc_diff0 + acc_diff1);
        while (i < m) : (i += 1) {
            const cv = cur[i];
            const pv = p[i];
            const dv = cv - pv;
            sum_cur += cv * cv;
            sum_prev += pv * pv;
            sum_diff += dv * dv;
        }
        const cur_norm = @sqrt(@max(0.0, sum_cur));
        const prev_norm = @sqrt(@max(0.0, sum_prev));
        const diff_norm = @sqrt(@max(0.0, sum_diff));
        return .{
            .l2_norm = cur_norm,
            .rel_delta = diff_norm / (prev_norm + eps),
        };
    } else {
        var acc0: Vec = @splat(0.0);
        var acc1: Vec = @splat(0.0);
        var i: usize = 0;
        while (i + 16 <= n) : (i += 16) {
            const c0: Vec = cur[i..][0..8].*;
            const c1: Vec = cur[i + 8 ..][0..8].*;
            acc0 += c0 * c0;
            acc1 += c1 * c1;
        }
        while (i + 8 <= n) : (i += 8) {
            const c0: Vec = cur[i..][0..8].*;
            acc0 += c0 * c0;
        }
        var sum_cur: f32 = @reduce(.Add, acc0 + acc1);
        while (i < n) : (i += 1) {
            sum_cur += cur[i] * cur[i];
        }
        return .{ .l2_norm = @sqrt(@max(0.0, sum_cur)), .rel_delta = 0.0 };
    }
}

/// Compute residual L2 norm and optional relative delta directly over fp16 (u16) handoff buffers.
pub fn computeResidualStatsF16(cur: []const u16, prev: ?[]const u16) ResidualStats {
    const n = cur.len;
    if (n == 0) return .{};
    const Vec16 = @Vector(8, f16);
    const Vec32 = @Vector(8, f32);
    const eps: f32 = 1e-6;

    if (prev) |p| {
        const m = @min(n, p.len);
        var acc_cur: Vec32 = @splat(0.0);
        var acc_prev: Vec32 = @splat(0.0);
        var acc_diff: Vec32 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= m) : (i += 8) {
            const ch: Vec16 = @bitCast(cur[i..][0..8].*);
            const ph: Vec16 = @bitCast(p[i..][0..8].*);
            const c: Vec32 = @floatCast(ch);
            const pv: Vec32 = @floatCast(ph);
            const d = c - pv;
            acc_cur += c * c;
            acc_prev += pv * pv;
            acc_diff += d * d;
        }
        var sum_cur: f32 = @reduce(.Add, acc_cur);
        var sum_prev: f32 = @reduce(.Add, acc_prev);
        var sum_diff: f32 = @reduce(.Add, acc_diff);
        while (i < m) : (i += 1) {
            const c = f16BitsToF32(cur[i]);
            const pv = f16BitsToF32(p[i]);
            const d = c - pv;
            sum_cur += c * c;
            sum_prev += pv * pv;
            sum_diff += d * d;
        }
        return .{
            .l2_norm = @sqrt(@max(0.0, sum_cur)),
            .rel_delta = @sqrt(@max(0.0, sum_diff)) / (@sqrt(@max(0.0, sum_prev)) + eps),
        };
    } else {
        var acc_cur: Vec32 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= n) : (i += 8) {
            const ch: Vec16 = @bitCast(cur[i..][0..8].*);
            const c: Vec32 = @floatCast(ch);
            acc_cur += c * c;
        }
        var sum_cur: f32 = @reduce(.Add, acc_cur);
        while (i < n) : (i += 1) {
            const c = f16BitsToF32(cur[i]);
            sum_cur += c * c;
        }
        return .{ .l2_norm = @sqrt(@max(0.0, sum_cur)), .rel_delta = 0.0 };
    }
}

/// Compute residual L2 norm and optional relative delta directly over bf16 (u16) handoff buffers.
pub fn computeResidualStatsBF16(cur: []const u16, prev: ?[]const u16) ResidualStats {
    const n = cur.len;
    if (n == 0) return .{};
    const VecU32 = @Vector(8, u32);
    const Vec32 = @Vector(8, f32);
    const eps: f32 = 1e-6;

    if (prev) |p| {
        const m = @min(n, p.len);
        var acc_cur: Vec32 = @splat(0.0);
        var acc_prev: Vec32 = @splat(0.0);
        var acc_diff: Vec32 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= m) : (i += 8) {
            var cu: [8]u32 = undefined;
            var pu: [8]u32 = undefined;
            inline for (0..8) |lane| {
                cu[lane] = @as(u32, cur[i + lane]) << 16;
                pu[lane] = @as(u32, p[i + lane]) << 16;
            }
            const c: Vec32 = @bitCast(@as(VecU32, cu));
            const pv: Vec32 = @bitCast(@as(VecU32, pu));
            const d = c - pv;
            acc_cur += c * c;
            acc_prev += pv * pv;
            acc_diff += d * d;
        }
        var sum_cur: f32 = @reduce(.Add, acc_cur);
        var sum_prev: f32 = @reduce(.Add, acc_prev);
        var sum_diff: f32 = @reduce(.Add, acc_diff);
        while (i < m) : (i += 1) {
            const c = bf16BitsToF32(cur[i]);
            const pv = bf16BitsToF32(p[i]);
            const d = c - pv;
            sum_cur += c * c;
            sum_prev += pv * pv;
            sum_diff += d * d;
        }
        return .{
            .l2_norm = @sqrt(@max(0.0, sum_cur)),
            .rel_delta = @sqrt(@max(0.0, sum_diff)) / (@sqrt(@max(0.0, sum_prev)) + eps),
        };
    } else {
        var acc_cur: Vec32 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= n) : (i += 8) {
            var cu: [8]u32 = undefined;
            inline for (0..8) |lane| cu[lane] = @as(u32, cur[i + lane]) << 16;
            const c: Vec32 = @bitCast(@as(VecU32, cu));
            acc_cur += c * c;
        }
        var sum_cur: f32 = @reduce(.Add, acc_cur);
        while (i < n) : (i += 1) {
            const c = bf16BitsToF32(cur[i]);
            sum_cur += c * c;
        }
        return .{ .l2_norm = @sqrt(@max(0.0, sum_cur)), .rel_delta = 0.0 };
    }
}

/// Online symptom vector: hardware-blind regime-shift signals,
/// refreshed every round in `observeRound`/`applyLogitStats`.
pub const SymptomFeatures = struct {
    drift_ratio: f32 = 1.0,   // lat_ema_fast / lat_ema_slow; >1 = box slowing
    jitter_ratio: f32 = 1.0,  // verify p95 / p50; >1 = bursty tail latencies
    accept_slope: f32 = 0.0,  // accept_rate_fast - accept_rate_slow (trend)
    anomaly_score: f32 = 0.0, // EMA of |margin z| > 3 or non-finite margins
};

/// Fixed-size zero-allocation rolling latency tracker (EMA + p50/p95 ring buffer).
pub const StageLatencyTracker = struct {
    ring: [LAT_RING_CAP]f32 = @splat(0.0),
    head: usize = 0,
    count: usize = 0,
    ema_ms: f32 = 0.0,
    last_ms: f32 = 0.0,
    p50_ms: f32 = 0.0,
    p95_ms: f32 = 0.0,

    pub fn observe(self: *StageLatencyTracker, ms: f32) void {
        const v = if (std.math.isFinite(ms) and ms >= 0.0) ms else 0.0;
        self.last_ms = v;
        if (self.count == 0) {
            self.ema_ms = v;
        } else {
            self.ema_ms = 0.25 * v + 0.75 * self.ema_ms;
        }
        self.ring[self.head] = v;
        self.head = (self.head + 1) % LAT_RING_CAP;
        if (self.count < LAT_RING_CAP) self.count += 1;
        self.recomputeQuantiles();
    }

    fn recomputeQuantiles(self: *StageLatencyTracker) void {
        const n = self.count;
        if (n == 0) return;
        var sorted: [LAT_RING_CAP]f32 = undefined;
        @memcpy(sorted[0..n], self.ring[0..n]);
        // Insertion sort on <= 32 floats: branch-predictable, ~100 ns.
        var i: usize = 1;
        while (i < n) : (i += 1) {
            const key = sorted[i];
            var j: usize = i;
            while (j > 0 and sorted[j - 1] > key) : (j -= 1) {
                sorted[j] = sorted[j - 1];
            }
            sorted[j] = key;
        }
        self.p50_ms = sorted[n / 2];
        const p95_idx = @min(n - 1, (n * 95) / 100);
        self.p95_ms = sorted[p95_idx];
    }

    pub fn spikeRatio(self: *const StageLatencyTracker) f32 {
        if (self.count < 3 or self.p50_ms <= 1e-4) return 1.0;
        return self.last_ms / self.p50_ms;
    }
};

/// Live per-session telemetry tap. Zero heap allocations after init.
pub const TelemetryTap = struct {
    features: MetaFeatures = .{},
    stages: [StageId.COUNT]StageLatencyTracker = @splat(StageLatencyTracker{}),
    alt_route_lat: StageLatencyTracker = .{},

    // Fixed ring buffer of recent emitted tokens for n-gram repetition & loop detection.
    tok_ring: [TOKEN_RING_CAP]u32 = @splat(0),
    tok_len: usize = 0, // <= TOKEN_RING_CAP
    tok_head: usize = 0, // next write index

    // Context tracking
    max_context_len: usize = 8192,
    context_pos: usize = 0,

    // Rolling counters
    round_count: u64 = 0,
    margin_seen: bool = false,
    accept_seen: bool = false,
    anchor_seen: bool = false,
    tok_s_seen: bool = false,

    /// EMA of low-margin verify-gap observations: the live proxy for
    /// parity/divergence risk (borderline argmax flips). Emitted at
    /// trace feature slot 7.
    parity_risk_ema: f32 = 0.0,

    /// Hardware-blind online-symptom features: derived only from
    /// observed round wall times, accept rates, and logit margins — no
    /// hardware priors. MetaFeatures is size-locked at 128B, so these live
    /// beside it and are consumed by the online bandit + folded into the
    /// trace `load` slot.
    symptoms: SymptomFeatures = .{},
    lat_ema_fast_ms: f32 = 0.0, // ~8-round EMA of total round wall ms
    lat_ema_slow_ms: f32 = 0.0, // ~64-round EMA of total round wall ms
    margin_variance: f32 = 0.0,

    pub fn init(max_context_len: usize) TelemetryTap {
        return .{
            .max_context_len = if (max_context_len > 0) max_context_len else 8192,
        };
    }

    pub fn resetSession(self: *TelemetryTap, prompt_len: usize) void {
        const max_ctx = self.max_context_len;
        self.* = TelemetryTap.init(max_ctx);
        self.context_pos = prompt_len;
        self.features.context_pos = @floatFromInt(prompt_len);
        self.features.kv_occupancy_ratio = @min(1.0, @as(f32, @floatFromInt(prompt_len)) / @as(f32, @floatFromInt(max_ctx)));
    }

    /// Record latency (milliseconds) for any pipeline stage.
    pub fn observeStageLatency(self: *TelemetryTap, stage: StageId, ms: f32) void {
        const idx = @intFromEnum(stage);
        self.stages[idx].observe(ms);
        self.syncStageFeatures();
    }

    /// Record latency (milliseconds) for an alternate worker route (for contention steering).
    pub fn observeAltRouteLatency(self: *TelemetryTap, ms: f32) void {
        self.alt_route_lat.observe(ms);
        const prim = self.stages[@intFromEnum(StageId.verify)].ema_ms;
        if (prim > 1e-4 and self.alt_route_lat.ema_ms > 1e-4) {
            self.features.alt_route_lat_ratio = prim / self.alt_route_lat.ema_ms;
        }
    }

    /// Update external engine/hardware signals (queue depth, VRAM pressure).
    pub fn observeHardwareState(self: *TelemetryTap, queue_depth: f32, vram_pressure: f32) void {
        self.features.queue_depth = @max(0.0, queue_depth);
        self.features.vram_pressure = std.math.clamp(vram_pressure, 0.0, 1.0);
    }

    /// Observe raw fp16 logits record from `FLAG_SEND_LOGITS` (non-verify step).
    pub fn observeLogitsF16(self: *TelemetryTap, bits: []const u16) LogitStats {
        const st = analyzeLogitsF16(bits);
        self.applyLogitStats(st);
        return st;
    }

    /// Observe raw fp32 logits vector.
    pub fn observeLogitsF32(self: *TelemetryTap, logits: []const f32) LogitStats {
        const st = analyzeLogitsF32(logits);
        self.applyLogitStats(st);
        return st;
    }

    /// Observe per-position fp16 top1-top2 gaps emitted by `VERIFY | SEND_LOGITS`.
    /// Uses the last emitted position (`accepted_count` index, clamped to gaps.len - 1)
    /// as the live step signal, matching the exact token about to anchor the next draft.
    pub fn observeVerifyGapsF16(self: *TelemetryTap, gap_bits: []const u16, accepted_count: usize) LogitStats {
        if (gap_bits.len == 0) return .{};
        const pos = @min(accepted_count, gap_bits.len - 1);
        const gap = f16BitsToF32(gap_bits[pos]);
        const st = statsFromMargin(gap);
        self.applyLogitStats(if (std.math.isFinite(gap)) st else .{ .margin = gap });
        return st;
    }

    pub fn applyLogitStats(self: *TelemetryTap, st: LogitStats) void {
        // Score against the previous distribution. Mixing this round's mean
        // with last round's second moment made ordinary rising gaps look corrupt.
        const delta = st.margin - self.features.logit_margin_ema;
        const invalid = !std.math.isFinite(st.margin);
        const bad = invalid or (self.margin_seen and delta * delta > 9 * @max(self.margin_variance, 1e-6));
        self.symptoms.anomaly_score = (if (bad) @as(f32, 0.3) else 0) + 0.7 * self.symptoms.anomaly_score;
        if (invalid) return;
        self.features.top1_prob = st.top1_prob;
        self.features.logit_margin = st.margin;
        self.features.topk_entropy = st.topk_entropy;
        if (!self.margin_seen) {
            self.features.logit_margin_ema = st.margin;
            self.margin_seen = true;
        } else {
            self.margin_variance = 0.65 * (self.margin_variance + 0.35 * delta * delta);
            self.features.logit_margin_ema += 0.35 * delta;
        }
        const risk: f32 = if (st.margin < PARITY_RISK_GAP) 1.0 else 0.0;
        self.parity_risk_ema = 0.35 * risk + 0.65 * self.parity_risk_ema;
    }

    /// Observe hidden-state handoff tensor (fp32) to compute SIMD L2 norm & layer delta.
    pub fn observeResidualF32(self: *TelemetryTap, cur: []const f32, prev: ?[]const f32) ResidualStats {
        const st = computeResidualStatsF32(cur, prev);
        self.features.residual_l2_norm = st.l2_norm;
        self.features.residual_rel_delta = st.rel_delta;
        return st;
    }

    /// Observe hidden-state handoff tensor (fp16) to compute SIMD L2 norm & layer delta.
    pub fn observeResidualF16(self: *TelemetryTap, cur: []const u16, prev: ?[]const u16) ResidualStats {
        const st = computeResidualStatsF16(cur, prev);
        self.features.residual_l2_norm = st.l2_norm;
        self.features.residual_rel_delta = st.rel_delta;
        return st;
    }

    /// Observe hidden-state handoff tensor (bf16) to compute SIMD L2 norm & layer delta.
    pub fn observeResidualBF16(self: *TelemetryTap, cur: []const u16, prev: ?[]const u16) ResidualStats {
        const st = computeResidualStatsBF16(cur, prev);
        self.features.residual_l2_norm = st.l2_norm;
        self.features.residual_rel_delta = st.rel_delta;
        return st;
    }

    pub fn rewind(self: *TelemetryTap, n: usize) void {
        self.context_pos -|= n;
        self.tok_head = (self.tok_head + TOKEN_RING_CAP - n % TOKEN_RING_CAP) % TOKEN_RING_CAP;
        self.tok_len -|= n;
    }

    /// Observe a speculative or monolith decode round: emitted tokens, offered/accepted
    /// draft counts, prefetch outcome, active K, and total round wall-clock ms.
    pub fn observeRound(
        self: *TelemetryTap,
        emitted: []const u32,
        offered_k: usize,
        accepted_m: usize,
        spec_active: bool,
        prefetch_attempted: bool,
        anchor_hit: bool,
        round_wall_ms: f32,
    ) void {
        self.round_count += 1;
        self.features.current_k = @floatFromInt(offered_k);
        self.features.spec_active = if (spec_active) 1.0 else 0.0;

        // Push emitted tokens into rolling ring and update repetition/loop detectors.
        for (emitted) |tok| {
            self.tok_ring[self.tok_head] = tok;
            self.tok_head = (self.tok_head + 1) % TOKEN_RING_CAP;
            if (self.tok_len < TOKEN_RING_CAP) self.tok_len += 1;
        }
        self.context_pos += emitted.len;
        self.features.context_pos = @floatFromInt(self.context_pos);
        self.features.kv_occupancy_ratio = @min(
            1.0,
            @as(f32, @floatFromInt(self.context_pos)) / @as(f32, @floatFromInt(self.max_context_len)),
        );
        self.updateCoherenceSignals();

        // Update speculative acceptance EMAs & streaks when drafts were offered.
        if (offered_k > 0) {
            const rate: f32 = @as(f32, @floatFromInt(accepted_m)) / @as(f32, @floatFromInt(offered_k));
            const m_f: f32 = @floatFromInt(accepted_m);
            if (!self.accept_seen) {
                self.features.accept_rate_fast = rate;
                self.features.accept_rate_slow = rate;
                self.features.mean_accepted_len = m_f;
                self.accept_seen = true;
            } else {
                // Fast: 4-round EMA (alpha = 2 / (4 + 1) = 0.4)
                self.features.accept_rate_fast = 0.4 * rate + 0.6 * self.features.accept_rate_fast;
                // Slow: 16-round EMA (alpha = 2 / (16 + 1) ≈ 0.117647)
                const alpha_slow: f32 = 2.0 / 17.0;
                self.features.accept_rate_slow = alpha_slow * rate + (1.0 - alpha_slow) * self.features.accept_rate_slow;
                self.features.mean_accepted_len = 0.35 * m_f + 0.65 * self.features.mean_accepted_len;
            }

            if (accepted_m == offered_k) {
                self.features.full_accept_streak += 1.0;
                self.features.full_reject_streak = 0.0;
            } else if (accepted_m == 0) {
                self.features.full_reject_streak += 1.0;
                self.features.full_accept_streak = 0.0;
            } else {
                self.features.full_accept_streak = 0.0;
                self.features.full_reject_streak = 0.0;
            }
        }

        if (prefetch_attempted) {
            const hit_v: f32 = if (anchor_hit) 1.0 else 0.0;
            if (!self.anchor_seen) {
                self.features.anchor_hit_ema = hit_v;
                self.anchor_seen = true;
            } else {
                self.features.anchor_hit_ema = 0.25 * hit_v + 0.75 * self.features.anchor_hit_ema;
            }
        }

        if (round_wall_ms > 1e-4 and emitted.len > 0) {
            const tok_s = (@as(f32, @floatFromInt(emitted.len)) * 1000.0) / round_wall_ms;
            if (!self.tok_s_seen) {
                self.features.step_tok_per_s_ema = tok_s;
                self.tok_s_seen = true;
            } else {
                self.features.step_tok_per_s_ema = 0.3 * tok_s + 0.7 * self.features.step_tok_per_s_ema;
            }
        }

        // online symptoms: latency drift (fast/slow EMA ratio) and
        // accept-rate slope. Both reset per session, zero hardware priors.
        if (std.math.isFinite(round_wall_ms) and round_wall_ms > 1e-4) {
            if (self.lat_ema_fast_ms <= 1e-4) {
                self.lat_ema_fast_ms = round_wall_ms;
                self.lat_ema_slow_ms = round_wall_ms;
            } else {
                self.lat_ema_fast_ms = 0.222 * round_wall_ms + 0.778 * self.lat_ema_fast_ms;
                self.lat_ema_slow_ms = 0.0308 * round_wall_ms + 0.9692 * self.lat_ema_slow_ms;
            }
            self.symptoms.drift_ratio = self.lat_ema_fast_ms / @max(self.lat_ema_slow_ms, 1e-4);
        }
        self.symptoms.accept_slope = self.features.accept_rate_fast - self.features.accept_rate_slow;
        self.syncStageFeatures();
    }

    pub fn snapshot(self: *const TelemetryTap) MetaFeatures {
        return self.features;
    }

    fn syncStageFeatures(self: *TelemetryTap) void {
        const draft = &self.stages[@intFromEnum(StageId.draft)];
        const verify = &self.stages[@intFromEnum(StageId.verify)];
        const prefill = &self.stages[@intFromEnum(StageId.prefill)];
        const shared = &self.stages[@intFromEnum(StageId.shared_expert)];
        const routed = &self.stages[@intFromEnum(StageId.routed_experts)];

        self.features.lat_draft_ema_ms = draft.ema_ms;
        self.features.lat_draft_p95_ms = draft.p95_ms;
        self.features.lat_verify_ema_ms = verify.ema_ms;
        self.features.lat_verify_p95_ms = verify.p95_ms;
        self.features.lat_prefill_ema_ms = prefill.ema_ms;
        self.features.lat_shared_expert_ema_ms = shared.ema_ms;
        self.features.lat_routed_experts_ema_ms = routed.ema_ms;

        var max_spike: f32 = 1.0;
        for (&self.stages) |*st| {
            const r = st.spikeRatio();
            if (r > max_spike) max_spike = r;
        }
        self.features.lat_stage_spike_ratio = max_spike;
        self.features.contention_ratio = verify.spikeRatio();
        self.symptoms.jitter_ratio = if (verify.p50_ms > 1e-4)
            verify.p95_ms / verify.p50_ms
        else
            1.0;
        self.features.round_overhead_ratio = if (verify.ema_ms > 1e-4)
            draft.ema_ms / (verify.ema_ms + 1e-4)
        else
            0.0;
    }

    inline fn recentToken(self: *const TelemetryTap, back_idx: usize) u32 {
        // back_idx = 0 is most recently emitted token.
        const pos = (self.tok_head + TOKEN_RING_CAP - 1 - back_idx) % TOKEN_RING_CAP;
        return self.tok_ring[pos];
    }

    /// O(1) bounded coherence check over the 64-token ring:
    /// 1) Detects exact periodic loops (period p in 1..8) at the tail -> `token_loop_count`.
    /// 2) Measures fraction of recent bigrams/trigrams repeated in the window -> `ngram_repeat_score`.
    fn updateCoherenceSignals(self: *TelemetryTap) void {
        const n = self.tok_len;
        if (n < 4) {
            self.features.token_loop_count = 0.0;
            self.features.ngram_repeat_score = 0.0;
            return;
        }

        // 1. Periodic tail loop detection (period 1..8).
        var best_reps: usize = 0;
        const max_p = @min(@as(usize, 8), n / 2);
        var p: usize = 1;
        while (p <= max_p) : (p += 1) {
            var matched: usize = 0;
            while (matched + p < n) : (matched += 1) {
                if (self.recentToken(matched) != self.recentToken(matched + p)) break;
            }
            const full_extra_periods = matched / p;
            if (full_extra_periods > best_reps) best_reps = full_extra_periods;
        }
        self.features.token_loop_count = @floatFromInt(best_reps);

        // 2. Rolling 2-gram / 3-gram repetition ratio over up to the last 16 positions.
        const probe_n = @min(@as(usize, 16), n - 2);
        var repeated: usize = 0;
        var idx: usize = 0;
        while (idx < probe_n) : (idx += 1) {
            const a0 = self.recentToken(idx);
            const a1 = self.recentToken(idx + 1);
            var j: usize = idx + 1;
            var found = false;
            while (j + 1 < n) : (j += 1) {
                if (self.recentToken(j) == a0 and self.recentToken(j + 1) == a1) {
                    found = true;
                    break;
                }
            }
            if (found) repeated += 1;
        }
        self.features.ngram_repeat_score = @as(f32, @floatFromInt(repeated)) / @as(f32, @floatFromInt(probe_n));
    }
};

// ============================ Unit Tests ============================

fn testNowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + ts.nsec;
}

test "MetaFeatures C-ABI layout and roundtrip" {
    try std.testing.expectEqual(@as(usize, 32 * 4), @sizeOf(MetaFeatures));
    try std.testing.expectEqual(@as(usize, FEATURE_DIM), FEATURE_NAMES.len);
    var f = MetaFeatures{};
    f.top1_prob = 0.91;
    f.logit_margin = 4.25;
    f.alt_route_lat_ratio = 1.75;
    const vec = f.asVector();
    try std.testing.expectApproxEqAbs(@as(f32, 0.91), vec[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.25), vec[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.75), vec[31], 1e-6);
    const rt = MetaFeatures.fromVector(vec.*);
    try std.testing.expectEqual(f, rt);
}

test "SIMD residual L2 norm and relative delta (f32, f16, bf16)" {
    var prev_f32: [64]f32 = undefined;
    var cur_f32: [64]f32 = undefined;
    var prev_f16: [64]u16 = undefined;
    var cur_f16: [64]u16 = undefined;
    var prev_bf16: [64]u16 = undefined;
    var cur_bf16: [64]u16 = undefined;
    for (0..64) |i| {
        const pv: f32 = 2.0;
        const cv: f32 = 3.0;
        prev_f32[i] = pv;
        cur_f32[i] = cv;
        prev_f16[i] = @bitCast(@as(f16, @floatCast(pv)));
        cur_f16[i] = @bitCast(@as(f16, @floatCast(cv)));
        prev_bf16[i] = @truncate(@as(u32, @bitCast(pv)) >> 16);
        cur_bf16[i] = @truncate(@as(u32, @bitCast(cv)) >> 16);
    }
    // ||cur|| = sqrt(64 * 9) = 24.0; ||prev|| = 16.0; ||diff|| = 8.0; rel_delta = 0.5
    const s32 = computeResidualStatsF32(&cur_f32, &prev_f32);
    try std.testing.expectApproxEqAbs(@as(f32, 24.0), s32.l2_norm, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), s32.rel_delta, 1e-4);

    const s16 = computeResidualStatsF16(&cur_f16, &prev_f16);
    try std.testing.expectApproxEqAbs(@as(f32, 24.0), s16.l2_norm, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), s16.rel_delta, 1e-3);

    const sbf = computeResidualStatsBF16(&cur_bf16, &prev_bf16);
    try std.testing.expectApproxEqAbs(@as(f32, 24.0), sbf.l2_norm, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), sbf.rel_delta, 1e-3);
}

test "Logit margin, top1_prob, and top-K entropy" {
    var logits: [64]f32 = @splat(-10.0);
    logits[7] = 5.0;
    logits[19] = 1.0;
    logits[42] = 0.0;
    const st = analyzeLogitsF32(&logits);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), st.margin, 1e-5);
    try std.testing.expect(st.top1_prob > 0.97 and st.top1_prob < 1.0);
    try std.testing.expect(st.topk_entropy > 0.0 and st.topk_entropy < 0.2);

    // Uniform logits -> high entropy, 0 margin
    const unif: [16]f32 = @splat(1.0);
    const stu = analyzeLogitsF32(&unif);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), stu.margin, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 16.0), stu.top1_prob, 1e-5);
    try std.testing.expectApproxEqAbs(@log(@as(f32, 16.0)), stu.topk_entropy, 1e-4);

    // f16 path matches f32
    var f16_bits: [64]u16 = undefined;
    for (logits, 0..) |v, idx| f16_bits[idx] = @bitCast(@as(f16, @floatCast(v)));
    const st16 = analyzeLogitsF16(&f16_bits);
    try std.testing.expectApproxEqAbs(st.margin, st16.margin, 1e-2);
    try std.testing.expectApproxEqAbs(st.topk_entropy, st16.topk_entropy, 1e-2);
}

test "Repetition score, token loop detector, and stage latency EMAs/p95" {
    var tap = TelemetryTap.init(4096);
    tap.resetSession(128);

    // Emit periodic 2-token loop [10, 20, 10, 20, 10, 20, 10, 20]
    const loop_toks = [_]u32{ 10, 20, 10, 20, 10, 20, 10, 20 };
    tap.observeRound(&loop_toks, 4, 4, true, true, true, 12.0);
    try std.testing.expect(tap.features.token_loop_count >= 3.0);
    try std.testing.expect(tap.features.ngram_repeat_score > 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), tap.features.full_accept_streak, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 136.0), tap.features.context_pos, 1e-6);

    // Stage latency p95 & spike detection
    for (0..20) |_| tap.observeStageLatency(.verify, 10.0);
    tap.observeStageLatency(.verify, 25.0);
    try std.testing.expect(tap.features.lat_verify_p95_ms >= 10.0);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), tap.features.contention_ratio, 0.1);
}

test "Telemetry extraction latency strictly under 10 us/step" {
    var tap = TelemetryTap.init(8192);
    tap.resetSession(512);
    var cur: [2560]f32 = undefined;
    var prev: [2560]f32 = undefined;
    for (0..2560) |i| {
        prev[i] = @as(f32, @floatFromInt(i % 17)) * 0.1;
        cur[i] = prev[i] + 0.02;
    }
    const gap_bits = [_]u16{
        @bitCast(@as(f16, 3.5)),
        @bitCast(@as(f16, 2.1)),
        @bitCast(@as(f16, 4.0)),
        @bitCast(@as(f16, 1.8)),
        @bitCast(@as(f16, 2.9)),
    };
    const emit = [_]u32{ 101, 202, 303, 404 };

    const iters: usize = 5000;
    var samples: [iters]u64 = undefined;
    var sink: f32 = 0.0;
    for (0..iters) |it| {
        const t0 = testNowNs();
        _ = tap.observeResidualF32(&cur, &prev);
        _ = tap.observeVerifyGapsF16(&gap_bits, 3);
        tap.observeStageLatency(.draft, 4.5);
        tap.observeStageLatency(.verify, 18.0);
        tap.observeRound(&emit, 4, @intCast(it % 5), true, true, (it % 3) == 0, 22.5);
        samples[it] = @intCast(testNowNs() - t0);
        sink += tap.snapshot().logit_margin_ema;
    }
    std.mem.doNotOptimizeAway(sink);
    std.mem.doNotOptimizeAway(&samples);
    std.mem.sort(u64, &samples, {}, std.sort.asc(u64));
    const median_us = @as(f64, @floatFromInt(samples[iters / 2])) / 1000.0;
    // Strict < 10 us/step budget in optimized builds (measured ~0.38 us/step ReleaseFast).
    const budget_us: f64 = if (@import("builtin").mode == .debug) 100.0 else 10.0;
    try std.testing.expect(median_us < budget_us);
}
