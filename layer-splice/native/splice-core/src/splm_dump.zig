// splm_dump.zig — SPLM blob inspector used by the Python/Zig round-trip
// loader test (tools/test_metacontroller.py). Not part of the serving path.
//
// Usage: splm-dump <blob.splm> [f32,f32,...]
//   Prints header as JSON; when an input vector is given, also prints the
//   forward output and the elapsed forward-pass time in microseconds.

const std = @import("std");
const os = @import("os_compat.zig");
const splm = @import("splm.zig");

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    var args_list = try os.ArgsList.init(alloc, init.minimal.args);
    defer args_list.deinit();
    const args = args_list.items;
    if (args.len < 2) return error.Usage;

    const path = args[1];
    var m = try splm.loadFile(alloc, path, 64 << 20);
    defer m.deinit();

    var out = std.Io.Writer.Allocating.init(alloc);
    const w = &out.writer;
    try w.print("{{\"in_dim\":{d},\"hidden_dim\":{d},\"out_dim\":{d},\"raw_feat_dim\":{d},\"action_mask\":{d}}}", .{ m.in_dim, m.hidden_dim, m.out_dim, m.raw_feat_dim, m.action_mask orelse 0 });

    if (args.len >= 3) {
        const x = try alloc.alloc(f32, m.in_dim);
        var it = std.mem.splitScalar(u8, args[2], ',');
        var i: usize = 0;
        while (it.next()) |tok| : (i += 1) x[i] = try std.fmt.parseFloat(f32, tok);
        m.normalize(x);
        const scratch = try alloc.alloc(f32, m.hidden_dim);
        const y = try alloc.alloc(f32, m.out_dim);
        const t0 = os.nowUs();
        m.forward(x, scratch, y);
        const us = os.nowUs() - t0;
        try w.print("\n{{\"out\":[", .{});
        for (y, 0..) |v, j| {
            if (j > 0) try w.print(",", .{});
            try w.print("{d:.9}", .{v});
        }
        try w.print("],\"fwd_us\":{d}}}\n", .{us});
    } else {
        try w.print("\n", .{});
    }
    os.FileHandle.stdout().writeAll(out.written()) catch {};
}
