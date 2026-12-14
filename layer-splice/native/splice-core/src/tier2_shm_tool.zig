// tier2_shm_tool.zig — CLI helper for cross-process Zig <-> Python SHM tests
// and <50 ns pollAdvisory microbenchmarking.
const std = @import("std");
const bridge = @import("tier2_bridge.zig");

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + ts.nsec;
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const args = try init.minimal.args.toSlice(alloc);
    defer alloc.free(args);

    if (args.len < 3) {
        std.debug.print("usage: tier2-shm-tool <create|push-and-poll|bench> <shm_path> [step_or_iters]\n", .{});
        return error.BadArgs;
    }
    const cmd = args[1];
    const path = args[2];

    if (std.mem.eql(u8, cmd, "create")) {
        var b = try bridge.Tier2Bridge.create(path, 16);
        defer b.close();
        b.prefix = .{ .misses = 6, .recurrence = 2, .cycle_progress = 1.25 };
        const feat = [_]f32{ 0.125, 4.0, 0.72, 1.85, 0.95, 0.15, 1.02, 0.01 };
        b.pushAndPublish(feat, .{
            .step = 16,
            .draft_k_cur = 4,
            .moe_k_train = 8,
            .vram_pressure = 0.25,
            .kv_occupancy = 0.12,
            .prompt_tokens = 256,
            .hardware_flags = bridge.abi.TIER2_HW_XKV_PREFILL_NODE | bridge.abi.TIER2_HW_DUAL_QUANT_DECODE,
        });
        var buf: [256]u8 = undefined;
        const msg = try std.fmt.bufPrint(&buf, "{{\"ok\":true,\"cmd\":\"create\",\"telem_seq\":{d},\"step\":16}}\n", .{b.regionConst().telemetry.telem_seq});
        _ = std.c.write(1, msg.ptr, msg.len);
        return;
    }

    if (std.mem.eql(u8, cmd, "push-and-poll")) {
        const step: u64 = if (args.len >= 4) try std.fmt.parseInt(u64, args[3], 10) else 17;
        var b = try bridge.Tier2Bridge.open(path);
        defer b.close();
        const feat = [_]f32{ 0.15, 4.0, 0.65, 2.10, 0.42, 0.20, 1.05, 0.05 };
        b.pushAndPublish(feat, .{ .step = step, .draft_k_cur = 4, .moe_k_train = 8 });

        const t0 = nowNs();
        const adv = b.pollAdvisory(step);
        const t1 = nowNs();
        const poll_ns = t1 - t0;

        var buf: [512]u8 = undefined;
        const msg = if (adv) |a|
            try std.fmt.bufPrint(&buf, "{{\"ok\":true,\"hit\":true,\"poll_ns\":{d},\"issued_step\":{d},\"valid_until_step\":{d},\"spiral_prob\":{d:.4},\"preemptive_action\":{d},\"recommended_moe_k\":{d},\"eq4_rescale_enabled\":{s},\"recommended_phase_route\":{d}}}\n", .{
                poll_ns, a.issued_step, a.valid_until_step, a.proactive_spiral_prob, @intFromEnum(a.preemptive_action), a.recommended_moe_k, if (a.eq4_rescale_enabled) "true" else "false", @intFromEnum(a.recommended_phase_route),
            })
        else
            try std.fmt.bufPrint(&buf, "{{\"ok\":true,\"hit\":false,\"poll_ns\":{d},\"stale\":{d},\"torn\":{d}}}\n", .{
                poll_ns, b.local_stale, b.local_torn,
            });
        _ = std.c.write(1, msg.ptr, msg.len);
        return;
    }

    if (std.mem.eql(u8, cmd, "bench")) {
        const iters: usize = if (args.len >= 4) try std.fmt.parseInt(usize, args[3], 10) else 500_000;
        var b = try bridge.Tier2Bridge.create(path, 1_000_000);
        defer b.close();
        b.writeAdvisoryForTest(.{
            .advisory_seq = 0,
            .issued_step = 1,
            .valid_until_step = 10_000_000,
            .issued_timestamp_ns = 1,
            .ane_exec_us = 95.0,
            .proactive_spiral_prob = 0.04,
            .spiral_prob_h8 = 0.02,
            .spiral_prob_h16 = 0.04,
            .preemptive_action = .none,
            .recommended_moe_k = 8,
            .eq4_rescale_enabled = false,
            .eq4_alpha_hint = 1.0,
            .moe_difficulty_score = 0.2,
            .recommended_phase_route = .keep_current,
            .route_confidence = 0.95,
            .backend_kind = bridge.abi.TIER2_BACKEND_APPLE_ANE_H13,
            .worker_alive_epoch = 1,
        });
        var acc: u64 = 0;
        const t0 = nowNs();
        for (0..iters) |i| {
            if (b.pollAdvisory(@intCast((i % 1000) + 1))) |a| {
                acc +%= a.recommended_moe_k;
            }
        }
        const t1 = nowNs();
        std.mem.doNotOptimizeAway(acc);
        const ns_per_poll = @as(f64, @floatFromInt(t1 - t0)) / @as(f64, @floatFromInt(iters));
        var buf: [256]u8 = undefined;
        const msg = try std.fmt.bufPrint(&buf, "{{\"ok\":true,\"iters\":{d},\"ns_per_poll\":{d:.3},\"acc\":{d}}}\n", .{ iters, ns_per_poll, acc });
        _ = std.c.write(1, msg.ptr, msg.len);
        return;
    }

    return error.UnknownCommand;
}
