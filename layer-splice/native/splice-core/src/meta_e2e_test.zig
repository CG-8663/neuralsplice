// meta_e2e_test.zig — End-to-end LSP1 SHM parity, KV-alignment, trace emission,
// and matched ABBA wall-clock steering tests for Pillars A & B.
const std = @import("std");
const mailbox = @import("mailbox.zig");
const driver = @import("driver.zig");
const coherence = @import("coherence.zig");
const telemetry = @import("telemetry.zig");
const metacontroller = @import("metacontroller.zig");
const component_router = @import("component_router.zig");

test {
    std.testing.refAllDecls(telemetry);
    std.testing.refAllDecls(metacontroller);
}

const Channel = mailbox.Channel;

fn sleepUs(us: u64) void {
    if (us == 0) return;
    var ts: std.c.timespec = .{
        .sec = @intCast(us / 1_000_000),
        .nsec = @intCast((us % 1_000_000) * 1000),
    };
    _ = std.c.nanosleep(&ts, null);
}

/// Deterministic synthetic "language model" whose next token depends strictly on
/// the exact KV prefix length and last token — so ANY KV drift immediately
/// corrupts emitted tokens and fails parity!
fn targetNextToken(kv: []const u32, pos_idx: usize) u32 {
    const prev = if (pos_idx > 0) kv[pos_idx - 1] else 7;
    const prev2 = if (pos_idx > 1) kv[pos_idx - 2] else 13;
    return ((prev *% 31 +% prev2 *% 17 +% @as(u32, @intCast(pos_idx * 13 + 5))) % 997) + 1;
}

/// Drafter agrees with target in "easy" regimes and disagrees in "hard" regimes.
/// Regime schedule over decode positions:
///   0..24:  easy (100% agree -> K should ramp up, prefetch ON)
///   24..44: hard (0% agree -> K shrinks & drops to monolith, prefetch OFF)
///   44..72: easy again (100% agree -> bounded probe recovers spec mode!)
fn draftNextToken(kv: []const u32, pos_idx: usize, prompt_len: usize) u32 {
    const dec_idx = if (pos_idx >= prompt_len) pos_idx - prompt_len else 0;
    const truth = targetNextToken(kv, pos_idx);
    if (dec_idx >= 24 and dec_idx < 44) {
        return (truth % 997) + 1000; // guaranteed mismatch in hard regime
    }
    return truth;
}

const MockWorkerCtx = struct {
    in_ch: *Channel,
    out_ch: *Channel,
    is_drafter: bool,
    prompt_len: usize,
    base_step_us: u64,
    kv_history: [512]u32 = @splat(0),
    kv_len: usize = 0,
    draft_rows: usize = 0,
    resets: usize = 0,
    corrupt_verify: bool = false,
    failed: bool = false,
};

fn mockWorkerLoop(ctx: *MockWorkerCtx) void {
    var payload_buf: [4096]u8 align(4) = undefined;
    var out_toks: [512]u32 = undefined;
    var out_gaps: [512]u16 = undefined;

    while (true) {
        ctx.in_ch.wait(30.0) catch {
            ctx.failed = true;
            return;
        };
        const rec = ctx.in_ch.peek();
        const flags = rec.flags;
        const end = (flags & mailbox.FLAG_END) != 0;
        const nb: usize = @intCast(@min(rec.nbytes, payload_buf.len));
        @memcpy(payload_buf[0..nb], rec.payload[0..nb]);
        ctx.in_ch.ack();

        const u32_in = @as([*]const u32, @ptrCast(@alignCast(&payload_buf)))[0 .. nb / 4];

        if ((flags & mailbox.FLAG_COMMIT) != 0) {
            const trim: usize = if (u32_in.len > 0) @intCast(u32_in[0]) else 0;
            if (trim == 0xFFFFFFFF) {
                ctx.resets += 1;
                ctx.kv_len = 0;
                if (end) return;
                continue;
            }
            if (trim > ctx.kv_len) {
                ctx.failed = true;
                return;
            }
            ctx.kv_len -= trim;
            if (end) return;
            continue;
        }

        if ((flags & mailbox.FLAG_DRAFT) != 0 and ctx.is_drafter) {
            const anchor = u32_in[0];
            const k: usize = @intCast(u32_in[1]);
            ctx.draft_rows += k;
            var cur = anchor;
            for (0..k) |di| {
                ctx.kv_history[ctx.kv_len] = cur;
                ctx.kv_len += 1;
                cur = draftNextToken(ctx.kv_history[0..ctx.kv_len], ctx.kv_len, ctx.prompt_len);
                out_toks[di] = cur;
                sleepUs(ctx.base_step_us);
            }
            _ = ctx.out_ch.produce(
                std.mem.sliceAsBytes(out_toks[0..k]),
                .{ 1, @intCast(k), 1 },
                0,
                end,
            ) catch {
                ctx.failed = true;
                return;
            };
            if (end) return;
            continue;
        }

        // Normal ingest or VERIFY batch: append all incoming tokens to KV.
        const s = u32_in.len;
        for (0..s) |i| {
            ctx.kv_history[ctx.kv_len] = u32_in[i];
            ctx.kv_len += 1;
            const nxt = if (ctx.is_drafter)
                draftNextToken(ctx.kv_history[0..ctx.kv_len], ctx.kv_len, ctx.prompt_len)
            else
                targetNextToken(ctx.kv_history[0..ctx.kv_len], ctx.kv_len);
            out_toks[i] = nxt;
            const dec_idx = if (ctx.kv_len >= ctx.prompt_len) ctx.kv_len - ctx.prompt_len else 0;
            const gap_f: f32 = if (dec_idx >= 24 and dec_idx < 44) 0.25 else 4.2;
            out_gaps[i] = @bitCast(@as(f16, @floatCast(gap_f)));
            sleepUs(ctx.base_step_us);
        }

        if ((flags & mailbox.FLAG_VERIFY) != 0) {
            if (ctx.corrupt_verify) out_toks[0] += 1;
            _ = ctx.out_ch.produce(
                std.mem.sliceAsBytes(out_toks[0..s]),
                .{ 1, @intCast(s), 1 },
                flags & ~mailbox.FLAG_END,
                end,
            ) catch {
                ctx.failed = true;
                return;
            };
            if ((flags & mailbox.FLAG_SEND_LOGITS) != 0) {
                _ = ctx.out_ch.produce(
                    std.mem.sliceAsBytes(out_gaps[0..s]),
                    .{ 1, @intCast(s), 1 },
                    0,
                    false,
                ) catch {
                    ctx.failed = true;
                    return;
                };
            }
        } else {
            const single = [_]u32{out_toks[s - 1]};
            _ = ctx.out_ch.produce(
                std.mem.sliceAsBytes(&single),
                .{ 1, 1, 1 },
                flags & ~mailbox.FLAG_END,
                end,
            ) catch {
                ctx.failed = true;
                return;
            };
        }
        if (end) return;
    }
}

const ChanPair = struct {
    a: Channel,
    b: Channel,
    path_a: [:0]u8,
    path_b: [:0]u8,

    fn create(alloc: std.mem.Allocator, session: []const u8, name_a: []const u8, name_b: []const u8) !ChanPair {
        var buf: [mailbox.lsp1.LSP1_PATH_MAX]u8 = undefined;
        const pa = try alloc.dupeSentinel(u8, try mailbox.channelPath(&buf, session, name_a), 0);
        errdefer alloc.free(pa);
        const pb = try alloc.dupeSentinel(u8, try mailbox.channelPath(&buf, session, name_b), 0);
        errdefer alloc.free(pb);
        _ = std.c.unlink(pa);
        _ = std.c.unlink(pb);
        var ca = try Channel.create(pa, name_a, 4096, mailbox.DTYPE_U32, 2);
        errdefer ca.close();
        var cb = try Channel.create(pb, name_b, 4096, mailbox.DTYPE_U32, 2);
        errdefer cb.close();
        return .{ .a = ca, .b = cb, .path_a = pa, .path_b = pb };
    }

    fn destroy(self: *ChanPair, alloc: std.mem.Allocator) void {
        self.a.close();
        self.b.close();
        _ = std.c.unlink(self.path_a);
        _ = std.c.unlink(self.path_b);
        alloc.free(self.path_a);
        alloc.free(self.path_b);
    }
};

// Overlapped drafting can hide a fixed worker sleep. Inject one primary
// latency sample on the driver thread after four real decode measurements.
fn injectFailoverSpike(ctx: *anyopaque, _: u32, _: ?[]const u8) !bool {
    const tap: *telemetry.TelemetryTap = @ptrCast(@alignCast(ctx));
    const primary = &tap.stages[@backingInt(telemetry.StageId.verify)];
    if (primary.count == 4) tap.observeStageLatency(.verify, 4 * primary.p95_ms);
    return true;
}

fn runScenario(
    alloc: std.mem.Allocator,
    session_tag: []const u8,
    prompt: []const u32,
    n_decode: usize,
    mode: enum { monolith, static_k4, meta_shadow, meta_on, meta_on_failover, pressure, rollback, bad_verify },
    target_us: u64,
    draft_us: u64,
    trace_path: ?[]const u8,
    throttle_on: bool,
) !struct { tokens: []u32, decode_s: f64, offered: usize, accepted: usize, throttle_parks: usize, stats: metacontroller.ControllerStats } {
    var tgt_pair = try ChanPair.create(alloc, session_tag, "drv2a", "b2drv");
    defer tgt_pair.destroy(alloc);
    var drf_pair = try ChanPair.create(alloc, session_tag, "d2w", "w2d");
    defer drf_pair.destroy(alloc);
    var alt_pair = try ChanPair.create(alloc, session_tag, "alt_in", "alt_out");
    defer alt_pair.destroy(alloc);

    var w_tgt_in = try Channel.open(tgt_pair.path_a, false, 5.0);
    defer w_tgt_in.close();
    var w_tgt_out = try Channel.open(tgt_pair.path_b, false, 5.0);
    defer w_tgt_out.close();

    var w_drf_in = try Channel.open(drf_pair.path_a, false, 5.0);
    defer w_drf_in.close();
    var w_drf_out = try Channel.open(drf_pair.path_b, false, 5.0);
    defer w_drf_out.close();

    var w_alt_in = try Channel.open(alt_pair.path_a, false, 5.0);
    defer w_alt_in.close();
    var w_alt_out = try Channel.open(alt_pair.path_b, false, 5.0);
    defer w_alt_out.close();

    var tgt_ctx = MockWorkerCtx{
        .in_ch = &w_tgt_in,
        .out_ch = &w_tgt_out,
        .is_drafter = false,
        .prompt_len = prompt.len,
        .base_step_us = target_us,
        .corrupt_verify = mode == .bad_verify,
    };
    var drf_ctx = MockWorkerCtx{
        .in_ch = &w_drf_in,
        .out_ch = &w_drf_out,
        .is_drafter = true,
        .prompt_len = prompt.len,
        .base_step_us = draft_us,
    };
    var alt_ctx = MockWorkerCtx{
        .in_ch = &w_alt_in,
        .out_ch = &w_alt_out,
        .is_drafter = false,
        .prompt_len = prompt.len,
        .base_step_us = target_us,
    };

    const t_tgt = try std.Thread.spawn(.{}, mockWorkerLoop, .{&tgt_ctx});
    var t_drf: ?std.Thread = null;
    var t_alt: ?std.Thread = null;
    if (mode != .monolith) {
        t_drf = try std.Thread.spawn(.{}, mockWorkerLoop, .{&drf_ctx});
    }
    if (mode == .meta_on_failover or mode == .pressure) {
        t_alt = try std.Thread.spawn(.{}, mockWorkerLoop, .{&alt_ctx});
    }

    var drf = driver.Drafter{ .inp = &drf_pair.a, .out = &drf_pair.b, .draft_op = mode == .static_k4 or mode == .meta_on, .alloc = alloc };
    const chunks = [_][]const u32{prompt};
    var res: driver.PipeResult = undefined;
    var mc_stats = metacontroller.ControllerStats{};

    var swaps: usize = 0;
    switch (mode) {
        .monolith => {
            res = try driver.runPipeline(alloc, &tgt_pair.a, &tgt_pair.b, &chunks, n_decode, false, true, .{});
        },
        .static_k4 => {
            res = try driver.runSpecPipeline(alloc, &tgt_pair.a, &tgt_pair.b, &chunks, prompt, n_decode, 4, &drf, true, true, throttle_on, .{});
        },
        .meta_shadow, .bad_verify, .rollback => {
            var mc = metacontroller.MetaController.init(alloc, .{
                .mode = .shadow,
                .base_k = 4,
                .has_drafter = true,
                .trace_path = trace_path,
            });
            defer mc.deinit();
            var watch = try coherence.Watchdog.init(alloc, .{});
            defer watch.deinit(alloc);
            const hooks: driver.Hooks = if (mode == .rollback) .{ .watch = &watch, .intervene = true } else .{};
            res = try driver.runSteeredSpecPipeline(alloc, &tgt_pair.a, &tgt_pair.b, &chunks, prompt, n_decode, &drf, null, null, &mc, true, throttle_on, hooks);
            mc_stats = mc.stats;
        },
        .meta_on => {
            var mc = metacontroller.MetaController.init(alloc, .{
                .mode = .on,
                .base_k = 4,
                .max_k = 12,
                .has_drafter = true,
                .trace_path = trace_path,
            });
            defer mc.deinit();
            var watch = try coherence.Watchdog.init(alloc, .{ .accept_floor = 0 });
            defer watch.deinit(alloc);
            res = try driver.runSteeredSpecPipeline(alloc, &tgt_pair.a, &tgt_pair.b, &chunks, prompt, n_decode, &drf, null, null, &mc, true, throttle_on, .{ .watch = &watch });
            try std.testing.expect(mc.tap.features.logit_margin > 0);
            try std.testing.expectEqual(n_decode, watch.step_n);
            try std.testing.expect(watch.accept_rounds > 0);
            try std.testing.expectEqual(watch.events.items.len, res.stats.watch_events);
            mc_stats = mc.stats;
        },
        .meta_on_failover, .pressure => {
            var mc = metacontroller.MetaController.init(alloc, .{
                .mode = .on,
                .base_k = 4,
                .max_k = 12,
                .has_drafter = true,
                .has_alt_route = true,
                .max_context_len = if (mode == .pressure) prompt.len + n_decode else 8192,
                .trace_path = trace_path,
            });
            defer mc.deinit();
            const alt_ch = driver.TargetChannels{ .in_ch = &alt_pair.a, .out_ch = &alt_pair.b };
            var router = component_router.ComponentRouter.init();
            _ = try router.register(.dense_ffn, 0, &tgt_pair.a, &tgt_pair.b);
            _ = try router.register(.dense_ffn, 1, &alt_pair.a, &alt_pair.b);
            if (mode == .pressure) {
                _ = try router.register(.prefill, 0, &tgt_pair.a, &tgt_pair.b);
                _ = try router.register(.prefill, 1, &alt_pair.a, &alt_pair.b);
                router.host_kv_arm = 1;
                router.min_dwell = 1000;
            }
            const router_ptr: ?*component_router.ComponentRouter = &router;
            const sink = driver.StepSink{ .ctx = &mc.tap, .emit = injectFailoverSpike };
            res = try driver.runSteeredSpecPipeline(alloc, &tgt_pair.a, &tgt_pair.b, &chunks, prompt, n_decode, &drf, alt_ch, router_ptr, &mc, true, throttle_on, .{ .sink = if (mode == .pressure) null else &sink });
            const rs = router.stats[@intFromEnum(component_router.Component.dense_ffn)];
            // The injected verify spike must force at least one live swap
            // onto the alternate engine mid-run, with no output drift.
            swaps = rs.swaps;
            mc_stats = mc.stats;
        },
    }

    t_tgt.join();
    if (t_drf) |th| th.join();
    if (t_alt) |th| th.join();
    try std.testing.expect(!tgt_ctx.failed);
    try std.testing.expect(!drf_ctx.failed);
    try std.testing.expect(!alt_ctx.failed);
    if (mode == .meta_on_failover) {
        try std.testing.expect(swaps > 0);
        try std.testing.expect(alt_ctx.kv_len > prompt.len);
        // No descriptors: reset on entry to an arm, not on every decode step.
        try std.testing.expect(alt_ctx.resets > 0);
        try std.testing.expect(tgt_ctx.resets + alt_ctx.resets <= swaps);
    }
    if (mode == .pressure) {
        try std.testing.expectEqual(1, tgt_ctx.resets);
        try std.testing.expectEqual(0, tgt_ctx.kv_len);
        try std.testing.expectEqual(prompt.len + n_decode - 1, alt_ctx.kv_len);
        try std.testing.expectEqual(1, mc_stats.kv_evictions);
    }
    if (mode == .static_k4) {
        // A hard stretch of rejections must not pay for a second chain every round.
        try std.testing.expect(drf_ctx.draft_rows >= res.stats.offered);
        // Prefetch-discard slack, derived from the mechanism: every drafted
        // round that is not a full accept can strand one pending lookahead
        // (~5 rows at K=4). Full accepts reuse theirs. The stock bound
        // charges the discard to the accepted run that produced it; throttle
        // probe rounds draft too and can strand a lookahead on a reject, so
        // they get the same 5-row allowance. Parked rounds never draft and
        // cannot discard. Zero probes -> exactly the stock bound.
        const probes = res.stats.throttle_parks / driver.Throttle.probe_every;
        try std.testing.expect(drf_ctx.draft_rows <= res.stats.offered + 5 * (res.stats.accepted / 4) + 5 * probes);
    }

    return .{
        .tokens = res.tokens,
        .decode_s = res.stats.t_decode_s,
        .offered = res.stats.offered,
        .accepted = res.stats.accepted,
        .throttle_parks = res.stats.throttle_parks,
        .stats = mc_stats,
    };
}

test "KV pressure replays to host before evicting device history without changing tokens" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const prompt: [84]u32 = @splat(23);
    const plain = try runScenario(arena.allocator(), "pressure-base", &prompt, 16, .monolith, 0, 0, null, false);
    const routed = try runScenario(arena.allocator(), "pressure-host", &prompt, 16, .pressure, 0, 0, null, false);
    try std.testing.expectEqualSlices(u32, plain.tokens, routed.tokens);
}

test "fixed and steered workers do not draft past the remaining token budget" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const prompt = &[_]u32{ 11, 22, 33, 44 };
    for ([_]usize{ 2, 3, 7, 8, 13, 28 }) |n| {
        const plain = try runScenario(alloc, "tail-greedy", prompt, n, .monolith, 0, 0, null, false);
        inline for (.{ .static_k4, .meta_shadow }) |mode| {
            const result = try runScenario(alloc, "tail-short", prompt, n, mode, 0, 0, null, false);
            try std.testing.expectEqualSlices(u32, plain.tokens, result.tokens);
            if (n == 28) {
                // Rejection with a shortened prefetch must trim only its actual rows.
                try std.testing.expect(result.accepted < result.offered);
            } else {
                // Perfect agreement: each round contributes one free target token.
                try std.testing.expectEqual(n - 1 - (n + 3) / 5, result.offered);
                try std.testing.expectEqual(result.offered, result.accepted);
            }
        }
    }
}

test "a divergent VERIFY argmax fails parity and logs the pre-action snapshot" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const path = try std.fmt.allocPrintSentinel(alloc, "/tmp/meta-bad-{d}.jsonl", .{std.c.getpid()}, 0);
    defer _ = std.c.unlink(path);
    _ = try runScenario(alloc, "mc-bad-verify", &.{ 11, 22, 33, 44 }, 8, .bad_verify, 0, 0, path, false);
    const data = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, alloc, .limited(65536));
    var lines = std.mem.tokenizeScalar(u8, data, '\n');
    const Row = struct { f: [8]f32, parity_ok: u8 };
    const row = try std.json.parseFromSliceLeaky(Row, alloc, lines.next().?, .{ .ignore_unknown_fields = true });
    try std.testing.expectEqual(@as(u8, 0), row.parity_ok);
    try std.testing.expectEqual(@as(f32, 4.0 / 8192.0), row.f[0]);
    try std.testing.expectEqual(@as(f32, 0), row.f[1]);
    try std.testing.expectEqual(@as(f32, 1), row.f[6]);
    const next = try std.json.parseFromSliceLeaky(Row, alloc, lines.next().?, .{ .ignore_unknown_fields = true });
    try std.testing.expectEqual(@as(f32, 4), next.f[1]);
}

test "End-to-end 100% bit-exact parity across monolith, static K=4, shadow, steered, and worker failover + trace JSONL" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const prompt = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
    const n_decode: usize = 72;
    const trace_path = "/tmp/splice-meta-e2e-trace.jsonl";
    _ = std.c.unlink(trace_path);
    defer _ = std.c.unlink(trace_path);

    const r_mono = try runScenario(alloc, "mc-test-mono", &prompt, n_decode, .monolith, 0, 0, null, false);
    const r_stat = try runScenario(alloc, "mc-test-stat", &prompt, n_decode, .static_k4, 0, 0, null, false);
    const r_shad = try runScenario(alloc, "mc-test-shad", &prompt, n_decode, .meta_shadow, 0, 0, null, false);
    const r_meta = try runScenario(alloc, "mc-test-meta", &prompt, n_decode, .meta_on, 200, 40, trace_path, false);
    const r_fail = try runScenario(alloc, "mc-test-fail", &prompt, n_decode, .meta_on_failover, 300, 50, null, false);
    // Opt-in variants: same scenario with the acceptance throttle enabled,
    // on BOTH speculative pipelines. The hard regime (positions 24..44, 0%
    // acceptance) must park rounds, and emitted tokens stay bit-exact.
    const r_stat_thr = try runScenario(alloc, "mc-test-stat-thr", &prompt, n_decode, .static_k4, 0, 0, null, true);
    const r_meta_thr = try runScenario(alloc, "mc-test-meta-thr", &prompt, n_decode, .meta_on, 0, 0, null, true);

    // 100% bit-exact token parity across ALL 5 runs!
    try std.testing.expectEqualSlices(u32, r_mono.tokens, r_stat.tokens);
    try std.testing.expectEqualSlices(u32, r_mono.tokens, r_shad.tokens);
    try std.testing.expectEqualSlices(u32, r_mono.tokens, r_meta.tokens);
    try std.testing.expectEqualSlices(u32, r_mono.tokens, r_fail.tokens);

    // Verify Metacontroller actually exercised dynamic K ramp-up, monolith fallback, AND probe recovery!
    try std.testing.expectEqual(r_meta.offered, r_meta.stats.k_sum);
    try std.testing.expectEqual(r_fail.offered, r_fail.stats.k_sum);
    try std.testing.expect(r_meta.stats.k_max >= 6);
    try std.testing.expect(r_meta.stats.monolith_steps >= 4);
    // Strict MC probe assertion restored: the throttle is opt-in and OFF in
    // this scenario, so probe recovery here is the metacontroller's own.
    try std.testing.expect(r_meta.stats.probes_issued >= 1);
    try std.testing.expect(r_meta.stats.meanDecideUs() < 50.0);

    // Verify worker contention failover actually switched to alternate route and kept 100% parity!
    try std.testing.expect(r_fail.stats.route_switches >= 1);

    // wFP #31 throttle wiring (zai wG8 #59): with the opt-in gate ENABLED,
    // the hard regime (positions 24..44, 0% acceptance) drags the EWMA under
    // the 0.50 floor and both pipelines must actually park rounds (k=0) -
    // not just compute the estimate - while emitting identical tokens via
    // the lossless k=0 path. With it disabled (default above), nothing can
    // ever park.
    try std.testing.expect(r_stat_thr.throttle_parks > 0);
    try std.testing.expect(r_meta_thr.throttle_parks > 0);
    try std.testing.expectEqualSlices(u32, r_mono.tokens, r_stat_thr.tokens);
    try std.testing.expectEqualSlices(u32, r_mono.tokens, r_meta_thr.tokens);
    // Opt-in pin: the disabled-by-default runs never park.
    try std.testing.expectEqual(@as(usize, 0), r_stat.throttle_parks);
    try std.testing.expectEqual(@as(usize, 0), r_meta.throttle_parks);

    // Verify trace file was written and contains valid JSONL records.
    const fd = std.c.open(trace_path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try std.testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    var tbuf: [65536]u8 = undefined;
    const n = std.c.read(fd, &tbuf, tbuf.len);
    try std.testing.expect(n > 100);
    const content = tbuf[0..@intCast(n)];
    var lines = std.mem.tokenizeScalar(u8, content, '\n');
    var line_count: usize = 0;
    while (lines.next()) |ln| {
        try std.testing.expect(std.mem.indexOf(u8, ln, "\"f\":[") != null);
        try std.testing.expect(std.mem.indexOf(u8, ln, "\"parity_ok\":1") != null);
        line_count += 1;
    }
    try std.testing.expect(line_count >= 10);
}

test "Matched ABBA wall-clock speedup with realistic draft/verify latencies (bit-exact)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const prompt = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
    const n_decode: usize = 72;
    // Scaled realistic latencies (2.5ms target verify, 0.6ms per draft step):
    // Mirrors ~25ms GPU target / ~6ms CPU draft step while keeping test fast.
    const a1 = try runScenario(alloc, "mc-abba-a1", &prompt, n_decode, .static_k4, 2500, 600, null, false);
    const b1 = try runScenario(alloc, "mc-abba-b1", &prompt, n_decode, .meta_on, 2500, 600, null, false);
    const b2 = try runScenario(alloc, "mc-abba-b2", &prompt, n_decode, .meta_on, 2500, 600, null, false);
    const a2 = try runScenario(alloc, "mc-abba-a2", &prompt, n_decode, .static_k4, 2500, 600, null, false);

    // 100% bit-exact parity on every ABBA arm
    try std.testing.expectEqualSlices(u32, a1.tokens, b1.tokens);
    try std.testing.expectEqualSlices(u32, a1.tokens, b2.tokens);
    try std.testing.expectEqualSlices(u32, a1.tokens, a2.tokens);

    const mean_static_s = 0.5 * (a1.decode_s + a2.decode_s);
    const mean_meta_s = 0.5 * (b1.decode_s + b2.decode_s);
    const speedup = mean_static_s / mean_meta_s;
    std.debug.print(
        "\n[ABBA realistic-latency] static_k4={d:.3}s ({d:.1} tok/s) vs metacontroller={d:.3}s ({d:.1} tok/s) -> {d:.2}x speedup (100% bit-exact)\n",
        .{
            mean_static_s,
            @as(f64, @floatFromInt(n_decode)) / mean_static_s,
            mean_meta_s,
            @as(f64, @floatFromInt(n_decode)) / mean_meta_s,
            speedup,
        },
    );
    try std.testing.expect(speedup > 1.05);
}

test "steered prefill honors expired deadline even with a queued output" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var pair = try ChanPair.create(alloc, "mc-test-deadline", "in", "out");
    defer pair.destroy(alloc);
    var mc = metacontroller.MetaController.init(alloc, .{ .mode = .on });
    defer mc.deinit();
    const ids = [_]u32{42};
    _ = try pair.b.produce(std.mem.sliceAsBytes(&ids), .{ 1, 1, 0 }, 0, false);
    try std.testing.expectError(error.Deadline, driver.runSteeredSpecPipeline(
        alloc,
        &pair.a,
        &pair.b,
        &.{&ids},
        &ids,
        1,
        null,
        null,
        null,
        &mc,
        false,
        false,
        .{ .deadline_us = 1 },
    ));
}

test "request-boundary reset returns resident worker KV to pos 0 (persistent door parity)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    const n_decode = 16;

    var tgt_pair = try ChanPair.create(alloc, "mc-test-reset", "drv2a", "b2drv");
    defer tgt_pair.destroy(alloc);
    var w_tgt_in = try Channel.open(tgt_pair.path_a, false, 5.0);
    defer w_tgt_in.close();
    var w_tgt_out = try Channel.open(tgt_pair.path_b, false, 5.0);
    defer w_tgt_out.close();

    var tgt_ctx = MockWorkerCtx{
        .in_ch = &w_tgt_in,
        .out_ch = &w_tgt_out,
        .is_drafter = false,
        .prompt_len = prompt.len,
        .base_step_us = 0,
    };
    const t = try std.Thread.spawn(.{}, mockWorkerLoop, .{&tgt_ctx});

    const chunks = [_][]const u32{&prompt};
    const r1 = try driver.runPipeline(alloc, &tgt_pair.a, &tgt_pair.b, &chunks, n_decode, false, false, .{});
    const first = try alloc.dupe(u32, r1.tokens);

    // No reset: a repeat request decodes on accumulated KV — output drifts.
    const r2 = try driver.runPipeline(alloc, &tgt_pair.a, &tgt_pair.b, &chunks, n_decode, false, false, .{});
    try std.testing.expect(!std.mem.eql(u32, first, r2.tokens));

    // Reset + same request: bit-exact vs the fresh-context run.
    try driver.resetWorkerKv(&tgt_pair.a);
    const r3 = try driver.runPipeline(alloc, &tgt_pair.a, &tgt_pair.b, &chunks, n_decode, false, false, .{});
    try std.testing.expectEqualSlices(u32, first, r3.tokens);

    const eos = [_]u32{0};
    _ = try tgt_pair.a.produce(std.mem.sliceAsBytes(&eos), .{ 1, 1, 0 }, mailbox.FLAG_END, true);
    t.join();
    try std.testing.expect(!tgt_ctx.failed);
}

test "component router fail-closed: no dispatch when every engine arm is dead" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const prompt = [_]u32{ 11, 22, 33, 44 };
    var tgt_pair = try ChanPair.create(alloc, "mc-test-failclosed", "drv2a", "b2drv");
    defer tgt_pair.destroy(alloc);
    var alt_pair = try ChanPair.create(alloc, "mc-test-failclosed", "alt_in", "alt_out");
    defer alt_pair.destroy(alloc);
    var router = component_router.ComponentRouter.init();
    _ = try router.register(.dense_ffn, 0, &tgt_pair.a, &tgt_pair.b);
    _ = try router.register(.dense_ffn, 1, &alt_pair.a, &alt_pair.b);
    router.markHealthy(.dense_ffn, 0, false);
    router.markHealthy(.dense_ffn, 1, false);
    var mc = metacontroller.MetaController.init(alloc, .{ .mode = .on, .has_drafter = false });
    defer mc.deinit();
    const chunks = [_][]const u32{&prompt};
    const alt_ch = driver.TargetChannels{ .in_ch = &alt_pair.a, .out_ch = &alt_pair.b };
    try std.testing.expectError(error.NoHealthyEngine, driver.runSteeredSpecPipeline(
        alloc, &tgt_pair.a, &tgt_pair.b, &chunks, &prompt, 4, null, alt_ch,
        &router, &mc, false, false, .{ .deadline_us = 1 },
    ));
    try std.testing.expectError(error.Timeout, tgt_pair.a.wait(0));
    try std.testing.expectError(error.Timeout, alt_pair.a.wait(0));
}

test "watchdog rollback discards entire verify span from trace and draft credits" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const path = try std.fmt.allocPrintSentinel(alloc, "/tmp/meta-rewind-{d}.jsonl", .{std.c.getpid()}, 0);
    defer _ = std.c.unlink(path);
    // This prefix yields 720 three times; the first two drafts trigger loop rollback.
    const prompt = [_]u32{ 420, 17 };
    const mono = try runScenario(alloc, "mc-rollback-ref", &prompt, 11, .monolith, 0, 0, null, false);
    const result = try runScenario(alloc, "mc-rollback", &prompt, 11, .rollback, 0, 0, path, false);
    try std.testing.expectEqualSlices(u32, mono.tokens, result.tokens);
    try std.testing.expectEqual(@as(usize, 8), result.accepted);
    const data = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, alloc, .limited(65536));
    var lines = std.mem.tokenizeScalar(u8, data, '\n');
    const first = lines.next().?;
    try std.testing.expect(std.mem.indexOf(u8, first, "\"accepted\":0") != null);
    try std.testing.expect(std.mem.indexOf(u8, first, "\"matched\":0") != null);
}
