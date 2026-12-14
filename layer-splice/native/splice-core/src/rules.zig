const std = @import("std");
const MetaFeatures = @import("telemetry.zig").MetaFeatures;

/// Only called in speculative mode with a positive cap. No allocations or I/O.
pub fn nextDepth(f: *const MetaFeatures, current: u8, max_k: u8, low_margin: bool, high_margin: bool, acc_blend: f32) u8 {
    var next_k: i32 = @intCast(@max(@as(u8, 1), current));
    if (f.full_reject_streak >= 1.0 or low_margin or f.accept_rate_fast < 0.35) {
        next_k = @max(1, @min(2, @divTrunc(next_k, 2)));
    } else if ((f.full_accept_streak >= 2.0 or (f.full_accept_streak >= 1.0 and high_margin)) and f.accept_rate_fast >= 0.72) {
        const step_up: i32 = if ((f.full_accept_streak >= 2.0 or high_margin) and next_k < 10) 2 else 1;
        next_k = @min(@as(i32, max_k), next_k + step_up);
    } else if (acc_blend >= 0.75 and f.mean_accepted_len >= @as(f32, @floatFromInt(next_k)) - 0.6) {
        next_k = @min(@as(i32, max_k), next_k + 1);
    } else {
        const overhead_damp: f32 = if (f.round_overhead_ratio > 0.50) 1.05 else 1.35;
        const target_f = @round(f.mean_accepted_len * overhead_damp + 1.0);
        const target_k: i32 = @intFromFloat(std.math.clamp(target_f, 1.0, @as(f32, @floatFromInt(max_k))));
        if (target_k > next_k) {
            next_k += 1;
        } else if (target_k < next_k) {
            next_k -= 1;
        }
    }
    return @intCast(std.math.clamp(next_k, 1, @as(i32, max_k)));
}

test "depth rule backs off on rejection and grows within the configured cap" {
    try std.testing.expectEqual(2, nextDepth(&.{ .full_reject_streak = 1 }, 8, 8, false, false, 0.5));
    try std.testing.expectEqual(5, nextDepth(&.{ .full_accept_streak = 2, .accept_rate_fast = 1 }, 4, 5, false, false, 1));
}
