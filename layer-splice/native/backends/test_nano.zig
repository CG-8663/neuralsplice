const std = @import("std");
const nano = @import("ls_nano.zig");

const ls_kv_desc = nano.ls_kv_desc;

const Fake = struct {
    position: u32 = 0,
    hidden: [2]f32 = .{ 0, 0 },
    norm: [2]f32 = .{ 0, 0 },
    partial: [2]f32 = .{ 0, 0 },
    argmax: u32 = 0,
    kv_dtype: u32 = 2,
    kv: [2][2][4]u8 = std.mem.zeroes([2][2][4]u8),
};

var last_open: ?*Fake = null;

export fn nano_ls_open(_: ?[*:0]const u8, _: u32, _: ?[*]u8, _: usize) ?*anyopaque {
    const state = std.heap.c_allocator.create(Fake) catch return null;
    state.* = .{};
    last_open = state;
    return state;
}

export fn nano_ls_close(h: ?*anyopaque) void {
    const state: *Fake = @ptrCast(@alignCast(h orelse return));
    std.heap.c_allocator.destroy(state);
}

fn fake(h: ?*anyopaque) *Fake {
    return @ptrCast(@alignCast(h orelse unreachable));
}

export fn nano_ls_n_embd(_: ?*anyopaque) u32 {
    return 2;
}
export fn nano_ls_n_vocab(_: ?*anyopaque) u32 {
    return 256;
}
export fn nano_ls_n_layers(_: ?*anyopaque) u32 {
    return 2;
}
export fn nano_ls_position(h: ?*anyopaque) u32 {
    return fake(h).position;
}
export fn nano_ls_set_position(h: ?*anyopaque, pos: u32) c_int {
    fake(h).position = pos;
    return 0;
}
export fn nano_ls_set_hidden(h: ?*anyopaque, src: ?[*]const f32, n: usize) c_int {
    if (n != 2 or src == null) return -1;
    @memcpy(&fake(h).hidden, src.?[0..2]);
    return 0;
}
export fn nano_ls_get_hidden(h: ?*anyopaque, dst: ?[*]f32, n: usize) c_int {
    if (n != 2 or dst == null) return -1;
    @memcpy(dst.?[0..2], &fake(h).hidden);
    return 0;
}
export fn nano_ls_set_norm(h: ?*anyopaque, src: ?[*]const f32, n: usize) c_int {
    if (n != 2 or src == null) return -1;
    @memcpy(&fake(h).norm, src.?[0..2]);
    return 0;
}
export fn nano_ls_get_norm(h: ?*anyopaque, dst: ?[*]f32, n: usize) c_int {
    if (n != 2 or dst == null) return -1;
    @memcpy(dst.?[0..2], &fake(h).norm);
    return 0;
}
export fn nano_ls_set_partial(h: ?*anyopaque, src: ?[*]const f32, n: usize) c_int {
    if (n != 2 or src == null) return -1;
    @memcpy(&fake(h).partial, src.?[0..2]);
    return 0;
}
export fn nano_ls_get_partial(h: ?*anyopaque, dst: ?[*]f32, n: usize) c_int {
    if (n != 2 or dst == null) return -1;
    @memcpy(dst.?[0..2], &fake(h).partial);
    return 0;
}
export fn nano_ls_step(h: ?*anyopaque, pos: u32, token: c_int, _: u32, _: u32, _: u32, _: c_int) c_int {
    const f = fake(h);
    if (pos != f.position) return -1;
    if (token >= 0) {
        f.hidden = .{ @floatFromInt(token), 0 };
        f.argmax = @intCast(token);
    } else {
        f.argmax = @intFromFloat(f.hidden[0]);
    }
    f.position += 1;
    return 0;
}
export fn nano_ls_argmax(h: ?*anyopaque, _: ?[*]f32) u32 {
    return fake(h).argmax;
}
export fn nano_ls_last_error(_: ?*anyopaque) ?[*:0]const u8 {
    return null;
}

export fn nano_ls_kv_desc(h: ?*anyopaque, layer: u32, which: u32, out: ?*ls_kv_desc) c_int {
    if (layer >= 2 or which > 1 or out == null) return -1;
    const pos = fake(h).position;
    out.?.* = .{
        .layer = layer,
        .which = which,
        .dtype = fake(h).kv_dtype,
        .hkv = 1,
        .t_live = pos,
        .d = 4,
        .pos = pos,
        .ring_start = 0,
        .capacity = 16,
    };
    return 0;
}

export fn nano_ls_kv_bytes(_: ?*anyopaque, layer: u32) usize {
    return if (layer < 2) 4 else 0;
}

export fn nano_ls_kv_raw_export(h: ?*anyopaque, layer: u32, which: c_int, dst: ?[*]u8, cap: usize) i64 {
    if (layer >= 2 or which < 0 or which > 1 or cap != 4 or dst == null) return -1;
    @memcpy(dst.?[0..4], &fake(h).kv[layer][@intCast(which)]);
    return 4;
}

export fn nano_ls_kv_raw_import(h: ?*anyopaque, layer: u32, which: c_int, src: ?[*]const u8, n: usize) c_int {
    if (layer >= 2 or which < 0 or which > 1 or n != 4 or src == null) return -1;
    @memcpy(&fake(h).kv[layer][@intCast(which)], src.?[0..4]);
    return 0;
}

export fn nano_ls_kv_export(h: ?*anyopaque, layer: u32, which: u32, dst: ?[*]u8, cap: usize) i64 {
    const f = fake(h);
    if (layer >= 2 or which > 1 or cap != f.position * 8) return -1;
    if (dst) |out| for (0..f.position) |i| {
        out[i * 8] = @intCast(i + 1);
        @memset(out[i * 8 + 1 .. i * 8 + 8], 0);
    };
    return @intCast(cap);
}

export fn nano_ls_kv_import(h: ?*anyopaque, desc: ?*const ls_kv_desc, src: ?[*]const u8, n: usize) c_int {
    const f = fake(h);
    const q = desc orelse return -1;
    if (q.layer >= 2 or q.which > 1 or q.dtype != 2 or q.hkv != 1 or
        q.d != 4 or q.t_live != q.pos or n != q.pos * 8) return -1;
    if (src == null) return -1;
    f.kv[q.layer][q.which][0] = src.?[0];
    return 0;
}

fn openFull() @TypeOf(nano.ls_engine_open("fake", 0, 2, 0, true, true, 32, null)) {
    var err: ?[*:0]const u8 = null;
    return nano.ls_engine_open("fake", 0, 2, 0, true, true, 32, &err);
}

fn descFor(e: *Fake, layer: u32, which: u32) !ls_kv_desc {
    var d: ls_kv_desc = undefined;
    try std.testing.expectEqual(@as(c_int, 0), nano_ls_kv_desc(e, layer, which, &d));
    return d;
}

test "draft advances and native rewind restores pre-verify state" {
    const e = openFull() orelse return error.OpenFailed;
    defer nano.ls_engine_close(e);
    const state = last_open.?;
    var ids: [3]u32 = undefined;
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_draft(e, 7, 3, &ids));
    try std.testing.expectEqual([3]u32{ 7, 7, 7 }, ids);
    try std.testing.expectEqual(@as(u32, 3), state.position);
    var out: u32 = 0;
    var token: u32 = 11;
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, -1, &token, 1, 8, &out, null));
    try std.testing.expectEqual(@as(u32, 1), nano.ls_engine_rewind(e, 1));
    try std.testing.expectEqual(@as(u32, 1), state.position);
    try std.testing.expectEqual(@as(u32, 1), nano.ls_engine_replay_count(e));
    try std.testing.expectEqual(std.math.maxInt(u32), nano.ls_engine_rewind(e, 99));
}

test "VERIFY rewind returns its snapshot checkpoint for worker replay" {
    const e = openFull() orelse return error.OpenFailed;
    defer nano.ls_engine_close(e);
    const state = last_open.?;
    var token: u32 = 4;
    var out: u32 = 0;
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, -1, &token, 1, 8, &out, null));
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, -1, &token, 1, 0, &out, null));
    try std.testing.expectEqual(@as(u32, 0), nano.ls_engine_rewind(e, 1));
    try std.testing.expectEqual(@as(u32, 0), state.position);
    try std.testing.expectEqual(@as(u32, 0), nano.ls_engine_replay_count(e));
}

// Reviewer repro (agent, PR #63), appended as given. It failed at 42a8f200 with
// `ls_engine_rewind` returning 0: the second VERIFY round rewound to the first
// round's start, because the snapshot was captured only while none existed and
// never released when a round completed.
test "second VERIFY round rewinds to its own start, not the first round's" {
    const e = openFull() orelse return error.OpenFailed;
    defer nano.ls_engine_close(e);
    var token: u32 = 4;
    var out: u32 = 0;
    // round 1: VERIFY at 0, keep 1 of 1 (worker trims nothing; no rewind)
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, -1, &token, 1, 8, &out, null));
    // round 2: VERIFY at 1 with two rows, worker keeps 2 (trims one row)
    var two = [_]u32{ 5, 6 };
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, -1, &two, 2, 8, &out, null));
    // ls_worker_generic accepts only start == pos (2) or start == verify_start (1)
    const start = nano.ls_engine_rewind(e, 2);
    try std.testing.expect(start == 1 or start == 2);
}

// The reviewer's third point: the suite ran one round per engine. DRAFT takes
// its snapshot unconditionally, so it never had the one-shot bug; this pins that
// a second DRAFT round still rewinds to its own start and not the first's.
test "a second DRAFT round rewinds to its own start, not the first round's" {
    const e = openFull() orelse return error.OpenFailed;
    defer nano.ls_engine_close(e);
    var prop: [2]u32 = .{ 0, 0 };
    // round 1: DRAFT K=2 at 0, then rewind keeping 1 of the 2 proposals.
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_draft(e, 0, 2, &prop));
    try std.testing.expectEqual(@as(u32, 1), nano.ls_engine_rewind(e, 1));
    // round 2: DRAFT K=2 from 1. Its snapshot must be at 1, not 0.
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_draft(e, 1, 2, &prop));
    try std.testing.expectEqual(@as(u32, 2), nano.ls_engine_rewind(e, 2));
    // Round 1's start is no longer a snapshot: rewinding to it restores nothing
    // natively and asks the worker to replay from its own history.
    try std.testing.expectEqual(std.math.maxInt(u32), nano.ls_engine_rewind(e, 0));
}

// The same cause, second symptom: a round that has ended must not keep owning
// the position, or ls_engine_set_position refuses for the rest of the session.
// A round ends at COMMIT (ls_worker_generic clears its verify_start there), so
// that is the forward that must release it.
test "a COMMIT ends the round and hands the position back" {
    const e = openFull() orelse return error.OpenFailed;
    defer nano.ls_engine_close(e);
    var token: u32 = 4;
    var out: u32 = 0;
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, -1, &token, 1, 8, &out, null));
    // While the round is pending, the position is the round's, not the driver's.
    try std.testing.expectEqual(@as(c_int, -1), nano.ls_engine_set_position(e, 0));
    // COMMIT (16), no VERIFY: the round is over.
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, -1, &token, 1, 16, &out, null));
    // Staying at the current position needs no snapshot and still answers.
    const here = last_open.?.position;
    try std.testing.expectEqual(here, nano.ls_engine_rewind(e, here));
    // But a rewind to an earlier position now has nothing to restore to, which
    // is what tells the worker to reopen instead of restoring a finished round.
    try std.testing.expect(here > 0);
    try std.testing.expectEqual(std.math.maxInt(u32), nano.ls_engine_rewind(e, here - 1));
    // The round no longer owns the position: the driver may set it.
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_set_position(e, 0));
}

test "hop replays reset only the model cursor" {
    var err: ?[*:0]const u8 = null;
    const e = nano.ls_engine_open("fake", 0, 2, 0, true, true, 32, &err) orelse return error.OpenFailed;
    defer nano.ls_engine_close(e);
    var first: u32 = 0;
    var second: u32 = 0;
    var a: u32 = 5;
    var b: u32 = 6;
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, 0, &a, 1, 0, &first, null));
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, 1, &b, 1, 0, &second, null));
    try std.testing.expectEqual(@as(u32, 1), last_open.?.position);
}

test "direct norm and routed-sum handoffs are exact and width checked" {
    const e = openFull() orelse return error.OpenFailed;
    defer nano.ls_engine_close(e);
    const input = [2]f32{ 0.25, -3.5 };
    var output: [2]f32 = undefined;
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_set_norm(e, &input, 2));
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_get_norm(e, &output, 2));
    try std.testing.expectEqual(input, output);
    try std.testing.expectEqual(@as(c_int, -1), nano.ls_engine_set_norm(e, &input, 1));
    const sum = [2]f32{ 7.5, -0.125 };
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_set_moe_partial(e, &sum, 2));
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_get_moe_partial(e, &output, 2));
    try std.testing.expectEqual(sum, output);
    try std.testing.expectEqual(input, last_open.?.norm);
    try std.testing.expectEqual(@as(c_int, -1), nano.ls_engine_get_moe_partial(e, &output, 3));
}

test "stage switch drives one engine through attention, control and norm" {
    const e = openFull() orelse return error.OpenFailed;
    defer nano.ls_engine_close(e);
    const state = last_open orelse return error.NoDevice;
    var out: [2]f32 = .{ 0, 0 };
    var emitted: u32 = 99;
    var tok: u32 = 7;
    // Position 0, layer 0, attention: a token goes in, hidden comes out, and
    // the worker position does not advance between stages of one position.
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_set_position(e, 0));
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_set_stage(e, 1));
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, 0, &tok, 1, 0, &out, null));
    try std.testing.expectEqual(@as(f32, 7), out[0]);
    try std.testing.expectEqual(@as(u32, 1), state.position);
    // The same instance, re-fed the hidden, is the intact-MLP control: an
    // MLP stage reads a hidden even at layer 0.
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_set_stage(e, 2));
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, 0, &out, 1, 0, &out, null));
    // Both stages ran at position 0, so the model cursor is back at 0 + 1.
    try std.testing.expectEqual(@as(u32, 1), state.position);
    // Only the norm stage emits, at whatever cursor the driver chooses.
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_set_stage(e, 3));
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, 1, &out, 1, 0, &emitted, null));
    try std.testing.expectEqual(@as(u32, 7), emitted);
    // Unknown stages and positions past the context are refused.
    try std.testing.expectEqual(@as(c_int, -1), nano.ls_engine_set_stage(e, 9));
    try std.testing.expectEqual(@as(c_int, -1), nano.ls_engine_set_position(e, 33));
}

test "a non-BF16 KV buffer is a named refusal at the size query, never a cast" {
    const e = openFull() orelse return error.OpenFailed;
    defer nano.ls_engine_close(e);
    const state = last_open orelse return error.NoDevice;
    var token: u32 = 7;
    var out: [2]f32 = .{ 0, 0 };
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(e, -1, &token, 1, 0, &out, null));
    var d = std.mem.zeroes(ls_kv_desc);
    var bytes: [64]u8 = undefined;
    // BF16: the size query answers and reports the native dtype.
    try std.testing.expect(nano.ls_engine_kv_export(e, &d, null, 0) > 0);
    try std.testing.expectEqual(@as(u32, 2), d.dtype);
    // FP32: refused by name at the size query, the descriptor still tells
    // the caller what the buffer really is, and nothing is copied.
    state.kv_dtype = 3;
    try std.testing.expectEqual(@as(usize, 0), nano.ls_engine_kv_export(e, &d, null, 0));
    const why = nano.ls_engine_last_error(e);
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(why.?), "BF16") != null);
    try std.testing.expectEqual(@as(u32, 3), d.dtype);
    try std.testing.expectEqual(@as(usize, 0), nano.ls_engine_kv_export(e, &d, &bytes, bytes.len));
}

test "KV import commits full span and rolls back a truncated later layer" {
    const source = openFull() orelse return error.OpenFailed;
    defer nano.ls_engine_close(source);
    const source_state = last_open.?;
    var token: u32 = 9;
    var out: u32 = 0;
    for (0..2) |_|
        try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_forward(source, -1, &token, 1, 0, &out, null));
    var bytes: [16]u8 = undefined;
    var d00 = std.mem.zeroes(ls_kv_desc);
    d00.layer = 0;
    d00.which = 0;
    try std.testing.expectEqual(@as(usize, 16), nano.ls_engine_kv_export(source, &d00, null, 0));
    try std.testing.expectEqual(@as(u32, 2), d00.dtype);
    try std.testing.expectEqual(@as(u32, 2), d00.pos);
    try std.testing.expectEqual(@as(u32, 2), d00.t_live);
    try std.testing.expectEqual(@as(usize, 16), nano.ls_engine_kv_export(source, &d00, &bytes, bytes.len));
    const dest = openFull() orelse return error.OpenFailed;
    defer nano.ls_engine_close(dest);
    const dest_state = last_open.?;
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_kv_import(dest, &d00, &bytes, bytes.len));
    const d01 = try descFor(source_state, 0, 1);
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_kv_import(dest, &d01, &bytes, bytes.len));
    const d10 = try descFor(source_state, 1, 0);
    try std.testing.expectEqual(@as(c_int, -1), nano.ls_engine_kv_import(dest, &d10, &bytes, bytes.len - 1));
    try std.testing.expectEqual(@as(u32, 0), dest_state.position);
    try std.testing.expectEqual(@as(u8, 0), dest_state.kv[0][0][0]);
    try std.testing.expect(std.mem.span(nano.ls_engine_last_error(dest).?).len > 0);
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_kv_import(dest, &d00, &bytes, bytes.len));
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_kv_import(dest, &d01, &bytes, bytes.len));
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_kv_import(dest, &d10, &bytes, bytes.len));
    const d11 = try descFor(source_state, 1, 1);
    try std.testing.expectEqual(@as(c_int, 0), nano.ls_engine_kv_import(dest, &d11, &bytes, bytes.len));
    try std.testing.expectEqual(@as(u32, 2), dest_state.position);
    try std.testing.expectEqual(bytes[0], dest_state.kv[0][0][0]);
}
