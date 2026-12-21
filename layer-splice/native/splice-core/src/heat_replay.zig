// heat_replay.zig — splice-heat-replay: offline replay of routed-expert traces
// through the equal-byte spill harness (expert_heat.zig, Astra mechanism #4).
// Emits per-policy telemetry JSON for receipts. Usage:
//
//   splice-heat-replay [--events N] [--seed S] [--trace FILE]
//                      [--layers L] [--experts E] [--topk K] [--fast F]
//                      [--expert-bytes B] [--link-gbps G] [--step-ns T]
//                      [--hot-per-layer H] [--hot-fraction F] [--drift-at D]
//
// --trace FILE: one layer-call per line, "layer e0 e1 ... eK" (decimal ints).
// Without --trace a deterministic TraceSpec-shaped synthetic trace is used.
// Exit 0 always; invariant breaks appear in the JSON (never hidden).

const std = @import("std");
const os = @import("os_compat.zig");
const eh = @import("expert_heat.zig");

fn argVal(argv: []const []const u8, i: *usize) ![]const u8 {
    i.* += 1;
    if (i.* >= argv.len) return error.MissingValue;
    return argv[i.*];
}

fn loadTrace(alloc: std.mem.Allocator, io: std.Io, cfg: eh.SimConfig, path: []const u8) ![]eh.RouteEvent {
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(1 << 28));
    var events: std.ArrayList(eh.RouteEvent) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const t = std.mem.trim(u8, line, " \t\r");
        if (t.len == 0 or t[0] == '#') continue;
        var it = std.mem.tokenizeScalar(u8, t, ' ');
        const layer = try std.fmt.parseInt(u16, it.next() orelse return error.BadTrace, 10);
        if (layer >= cfg.n_layers) return error.BadTrace;
        var ids: std.ArrayList(u32) = .empty;
        while (it.next()) |tok| {
            const e = try std.fmt.parseInt(u32, tok, 10);
            if (e >= cfg.n_experts) return error.BadTrace;
            try ids.append(alloc, e);
        }
        if (ids.items.len == 0) return error.BadTrace;
        try events.append(alloc, .{ .layer = layer, .experts = try ids.toOwnedSlice(alloc) });
    }
    return events.toOwnedSlice(alloc);
}

pub fn main(init: std.process.Init) !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // Qwen4-class spill default: 40 MoE layers, 256 experts, top-8, ~40%
    // residency — the 16-24 GB single-GPU shape (RTX 5060 Ti / RX 9070 / B60).
    var cfg = eh.SimConfig{
        .n_layers = 40,
        .n_experts = 256,
        .fast_slots = 96,
        .expert_bytes = 6_000_000,
        .link_bytes_per_ns = 32.0, // ~32 GB/s PCIe/eGPU-class
        .hit_ns = 400,
        .step_ns = 200_000, // ~0.2 ms exposed compute per layer-call
        .oracle_lead_events = 8,
        .ema_alpha = 0.1,
        .ema_warmup_events = 80,
        .ema_replan_every = 16,
    };
    var spec = eh.TraceSpec{ .n_events = 20_000 };
    var trace_path: ?[]const u8 = null;

    var args_list = try os.ArgsList.init(alloc, init.minimal.args);
    defer args_list.deinit();
    const argv = args_list.items;
    var i: usize = 1;
    while (i < argv.len) : (i += 1) {
        const a = argv[i];
        const eq = std.mem.eql;
        if (eq(u8, a, "--events")) {
            spec.n_events = try std.fmt.parseInt(usize, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--seed")) {
            spec.seed = try std.fmt.parseInt(u64, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--layers")) {
            cfg.n_layers = try std.fmt.parseInt(u32, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--experts")) {
            cfg.n_experts = try std.fmt.parseInt(u32, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--topk")) {
            spec.top_k = try std.fmt.parseInt(u32, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--fast")) {
            cfg.fast_slots = try std.fmt.parseInt(u32, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--expert-bytes")) {
            cfg.expert_bytes = try std.fmt.parseInt(u64, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--link-gbps")) {
            const g = try std.fmt.parseFloat(f64, try argVal(argv, &i));
            cfg.link_bytes_per_ns = g;
        } else if (eq(u8, a, "--step-ns")) {
            cfg.step_ns = try std.fmt.parseInt(u64, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--hit-ns")) {
            cfg.hit_ns = try std.fmt.parseInt(u64, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--lead")) {
            cfg.oracle_lead_events = try std.fmt.parseInt(u32, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--transitions")) {
            cfg.transition_slots = try std.fmt.parseInt(u32, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--hot-per-layer")) {
            spec.hot_per_layer = try std.fmt.parseInt(u32, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--hot-fraction")) {
            spec.hot_fraction = try std.fmt.parseFloat(f32, try argVal(argv, &i));
        } else if (eq(u8, a, "--drift-at")) {
            spec.drift_at = try std.fmt.parseInt(usize, try argVal(argv, &i), 10);
        } else if (eq(u8, a, "--trace")) {
            trace_path = try argVal(argv, &i);
        } else return error.UnknownFlag;
    }

    const events = if (trace_path) |p|
        try loadTrace(alloc, init.io, cfg, p)
    else
        try eh.genTrace(alloc, cfg, spec);

    var out = std.Io.Writer.Allocating.init(alloc);
    const w = &out.writer;
    try w.print(
        "{{\"config\":{{\"layers\":{d},\"experts\":{d},\"fast_slots\":{d},\"expert_bytes\":{d},\"link_bytes_per_ns\":{d:.2},\"fetch_ns\":{d},\"hit_ns\":{d},\"step_ns\":{d},\"transition_slots\":{d},\"events\":{d},\"top_k\":{d},\"policies\":{{",
        .{ cfg.n_layers, cfg.n_experts, cfg.fast_slots, cfg.expert_bytes, cfg.link_bytes_per_ns, eh.fetchNs(cfg), cfg.hit_ns, cfg.step_ns, cfg.transition_slots, events.len, spec.top_k },
    );
    var nat: eh.SimStats = .{};
    for ([_]eh.SpillPolicy{ .natural, .static_freq, .ema, .oracle }) |p| {
        const s = try eh.replay(alloc, cfg, p, events, &.{});
        if (p == .natural) nat = s;
        try w.print(
            "\"{s}\":{{\"routed\":{d},\"hits\":{d},\"joins\":{d},\"misses\":{d},\"hit_rate\":{d:.4},\"prefetch_issued\":{d},\"prefetch_landed\":{d},\"prefetch_hidden\":{d},\"prefetch_cancelled\":{d},\"prefetch_wasted\":{d},\"transitions\":{d},\"demand_promotions\":{d},\"replans\":{d},\"control_updates\":{d},\"control_ns\":{d},\"wait_on_prefetch_ns\":{d},\"prefetch_window_rejects\":{d},\"demand_bytes\":{d},\"prefetch_bytes\":{d},\"exposed_fetch_ns\":{d},\"wall_ns\":{d},\"queue_max\":{d},\"invariant_breaks\":{d}}},",
            .{ @tagName(p), s.routed, s.hits, s.joins, s.misses, s.hitRate(), s.prefetch_issued, s.prefetch_landed, s.prefetch_hidden, s.prefetch_cancelled, s.prefetch_wasted, s.transitions, s.demand_promotions, s.replans, s.control_updates, s.control_ns, s.demand_wait_on_prefetch_ns, s.prefetch_window_rejects, s.demand_bytes, s.prefetch_bytes, s.exposed_fetch_ns, s.wall_ns, s.queue_max_seen, s.invariant_breaks },
        );
    }
    try w.writeAll("\"derived\":{\"oracle_removed_pct_vs_natural\":");
    const ora = try eh.replay(alloc, cfg, .oracle, events, &.{});
    const ema = try eh.replay(alloc, cfg, .ema, events, &.{});
    try w.print("{d:.4},\"ema_removed_pct_vs_natural\":{d:.4},\"nat_wall_ns\":{d}", .{ ora.wallRemovedVs(&nat), ema.wallRemovedVs(&nat), nat.wall_ns });
    try w.writeAll("}}}}\n");
    try std.Io.File.stdout().writeStreamingAll(init.io, out.written());
}

test "argVal advances and bounds" {
    const argv = [_][]const u8{ "x", "--events", "5" };
    var i: usize = 1;
    try std.testing.expectEqualStrings("5", try argVal(&argv, &i));
    try std.testing.expectEqual(@as(usize, 2), i);
}
