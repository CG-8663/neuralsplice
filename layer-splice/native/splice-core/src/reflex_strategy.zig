//! Single-slot request head. Only prompt IDs are available at the decision boundary.
const std = @import("std");
const splm = @import("splm.zig");
const allocator = std.heap.c_allocator;
const Features = [6]f32;

// Bounded sketches keep long prompts off the per-token path. Training calls this same ABI.
export fn neural_reflex_features(tokens: [*]const u32, n: usize, out: *Features) void {
    const ids = tokens[0..@min(n, 512)];
    var counts: [1024]u16 = @splat(0);
    var pairs = std.StaticBitSet(4096).empty;
    var repeated: usize = 0;
    var pair_hits: usize = 0;
    var punctuation: usize = 0;
    var digits: usize = 0;
    var peak: u16 = 0;
    for (ids, 0..) |id, i| {
        const bin = (id *% 2654435761) >> 22;
        repeated += @intFromBool(counts[bin] != 0);
        counts[bin] += 1;
        peak = @max(peak, counts[bin]);
        // Byte-level BPE places ASCII digits at 15..24.
        digits += @intFromBool(id >= 15 and id <= 24);
        punctuation += @intFromBool(id < 256);
        if (i != 0) {
            const pair = ((ids[i - 1] *% 16777619 ^ id) *% 2654435761) >> 20;
            pair_hits += @intFromBool(pairs.isSet(pair));
            pairs.set(pair);
        }
    }
    const size: f32 = @floatFromInt(@max(1, ids.len));
    out.* = .{ size, @floatFromInt(repeated), @floatFromInt(pair_hits), @floatFromInt(peak), @floatFromInt(punctuation), @floatFromInt(digits) };
    for (out[1..]) |*v| v.* /= size;
}

export fn neural_reflex_load(path: [*:0]const u8) ?*splm.Splm {
    const model = allocator.create(splm.Splm) catch return null;
    model.* = splm.loadFile(allocator, std.mem.span(path), 8192) catch {
        allocator.destroy(model);
        return null;
    };
    if (model.in_dim != 6 or model.raw_feat_dim != 6 or model.hidden_dim != 12 or model.out_dim != 3) {
        neural_reflex_free(model);
        return null;
    }
    return model;
}

export fn neural_reflex_free(model: *splm.Splm) void {
    model.deinit();
    allocator.destroy(model);
}

export fn neural_reflex_pick(model: *const splm.Splm, tokens: [*]const u32, n: usize) c_int {
    if (n == 0) return 0;
    var x: Features = undefined;
    neural_reflex_features(tokens, n, &x);
    model.normalize(&x);
    var scratch: [12]f32 = undefined;
    var scores: [3]f32 = undefined;
    model.forward(&x, &scratch, &scores);
    var best: usize = 0;
    for (scores, 0..) |score, arm| {
        if (!std.math.isFinite(score)) return 0;
        if (score > scores[best]) best = arm;
    }
    return @intCast(best);
}
