// Nanoattention backend for the generic LayerSplice worker.
// The upstream shim owns model execution. This file owns absolute cursors,
// transactional KV import, pre-VERIFY snapshots, and serial full-model DRAFT.

const std = @import("std");

const ls_engine = opaque {};
const nano_ls = opaque {};

const LSP1_VERIFY: u32 = 8;
const LSP1_COMMIT: u32 = 16;
// Mirror lsp1.h; tests/unit/test_nano_backend_contract.py pins both values.
const LSP1_DTYPE_BF16: u32 = 2;
const LSP1_SEND_LOGITS: u32 = 2;

pub const ls_kv_desc = extern struct {
    layer: u32,
    which: u32,
    dtype: u32,
    hkv: u32,
    t_live: u32,
    d: u32,
    pos: u32,
    ring_start: u32,
    capacity: u32,
};

extern fn nano_ls_open(dir: ?[*:0]const u8, n_ctx: u32, err: ?[*]u8, err_cap: usize) ?*nano_ls;
extern fn nano_ls_close(h: ?*nano_ls) void;
extern fn nano_ls_n_embd(h: ?*nano_ls) u32;
extern fn nano_ls_n_vocab(h: ?*nano_ls) u32;
extern fn nano_ls_n_layers(h: ?*nano_ls) u32;
extern fn nano_ls_position(h: ?*nano_ls) u32;
extern fn nano_ls_set_position(h: ?*nano_ls, pos: u32) c_int;
extern fn nano_ls_set_hidden(h: ?*nano_ls, src: ?[*]const f32, n: usize) c_int;
extern fn nano_ls_get_hidden(h: ?*nano_ls, dst: ?[*]f32, n: usize) c_int;
extern fn nano_ls_set_norm(h: ?*nano_ls, src: ?[*]const f32, n: usize) c_int;
extern fn nano_ls_get_norm(h: ?*nano_ls, dst: ?[*]f32, n: usize) c_int;
extern fn nano_ls_set_partial(h: ?*nano_ls, src: ?[*]const f32, n: usize) c_int;
extern fn nano_ls_get_partial(h: ?*nano_ls, dst: ?[*]f32, n: usize) c_int;
extern fn nano_ls_step(h: ?*nano_ls, pos: u32, token: c_int, lo: u32, hi: u32, parts: u32, emit: c_int) c_int;
extern fn nano_ls_argmax(h: ?*nano_ls, logits_out: ?[*]f32) u32;
extern fn nano_ls_kv_desc(h: ?*nano_ls, layer: u32, which: u32, out: ?*ls_kv_desc) c_int;
extern fn nano_ls_kv_export(h: ?*nano_ls, layer: u32, which: u32, dst: ?[*]u8, cap: usize) i64;
extern fn nano_ls_kv_import(h: ?*nano_ls, desc: ?*const ls_kv_desc, src: ?[*]const u8, n: usize) c_int;
extern fn nano_ls_kv_bytes(h: ?*nano_ls, layer: u32) usize;
extern fn nano_ls_kv_raw_export(h: ?*nano_ls, layer: u32, which: c_int, dst: ?[*]u8, cap: usize) i64;
extern fn nano_ls_kv_raw_import(h: ?*nano_ls, layer: u32, which: c_int, src: ?[*]const u8, n: usize) c_int;
extern fn nano_ls_last_error(h: ?*nano_ls) ?[*:0]const u8;

const NanoEng = struct {
    h: *nano_ls,
    n_embd: u32,
    n_vocab: u32,
    n_layers: u32,
    n_owned: u32,
    lo: u32,
    hi: u32,
    parts: u32,
    // Active stage. Equals parts until ls_engine_set_stage switches it, so
    // the generic worker path is unchanged; n_ctx bounds set_position.
    stage: u32,
    switched: bool = false,
    n_ctx: u32,
    first: bool,
    last: bool,
    pos_base: u32 = 0,
    verify_snapshot: ?[]u8 = null,
    verify_snapshot_pos: u32 = 0,
    draft_tokens: ?[]u32 = null,
    draft_start: u32 = 0,
    last_replay: u32 = 0,
    import_snapshot: ?[]u8 = null,
    import_snapshot_pos: u32 = 0,
    import_active: bool = false,
    import_next_layer: u32 = 0,
    import_next_which: u32 = 0,
    import_pos: u32 = 0,
    err_buf: [512]u8 = undefined,
    err_len: usize = 0,

    fn fail(self: *NanoEng, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.err_buf, fmt, args) catch return;
        self.err_len = s.len;
    }
};

fn eng(e: ?*ls_engine) *NanoEng {
    return @ptrCast(@alignCast(e));
}

fn freeSnapshot(slot: *?[]u8) void {
    if (slot.*) |bytes| std.heap.c_allocator.free(bytes);
    slot.* = null;
}

fn captureSnapshot(p: *NanoEng, slot: *?[]u8, saved_pos: *u32) bool {
    freeSnapshot(slot);
    var total: usize = 0;
    for (0..p.n_layers) |layer| {
        const bytes = nano_ls_kv_bytes(p.h, @intCast(layer));
        if (bytes == 0) return false;
        total = std.math.add(usize, total, bytes * 2) catch return false;
    }
    const data = std.heap.c_allocator.alloc(u8, total) catch return false;
    errdefer std.heap.c_allocator.free(data);
    var offset: usize = 0;
    for (0..p.n_layers) |layer| {
        for (0..2) |which| {
            const bytes = nano_ls_kv_bytes(p.h, @intCast(layer));
            const got = nano_ls_kv_raw_export(p.h, @intCast(layer), @intCast(which), data.ptr + offset, bytes);
            if (got < 0 or @as(usize, @intCast(got)) != bytes) {
                std.heap.c_allocator.free(data);
                return false;
            }
            offset += bytes;
        }
    }
    slot.* = data;
    saved_pos.* = p.pos_base;
    return true;
}

fn restoreSnapshot(p: *NanoEng, data: []const u8, pos: u32) bool {
    var offset: usize = 0;
    for (0..p.n_layers) |layer| {
        for (0..2) |which| {
            const bytes = nano_ls_kv_bytes(p.h, @intCast(layer));
            if (offset + bytes > data.len) return false;
            if (nano_ls_kv_raw_import(p.h, @intCast(layer), @intCast(which), data.ptr + offset, bytes) != 0) return false;
            offset += bytes;
        }
    }
    if (nano_ls_set_position(p.h, pos) != 0) return false;
    p.pos_base = pos;
    return true;
}

fn fullDrafter(p: *const NanoEng) bool {
    return p.first and p.last and p.parts == 0 and p.lo == 0 and p.hi == p.n_layers;
}

fn checkedBytes(desc: ls_kv_desc) ?usize {
    var n = std.math.mul(usize, desc.hkv, desc.t_live) catch return null;
    n = std.math.mul(usize, n, desc.d) catch return null;
    return std.math.mul(usize, n, 2) catch null;
}

pub export fn ls_engine_open(model_path: ?[*:0]const u8, lo: c_int, hi: c_int, parts: c_int, first: bool, last: bool, n_ctx: c_int, err: ?*?[*:0]const u8) ?*ls_engine {
    var e: NanoEng = .{
        .h = undefined,
        .n_embd = 0,
        .n_vocab = 0,
        .n_layers = 0,
        .n_owned = 0,
        .lo = @intCast(@max(lo, 0)),
        .hi = @intCast(@max(hi, 0)),
        .parts = @intCast(@max(parts, 0)),
        .stage = @intCast(@max(parts, 0)),
        .n_ctx = @intCast(@max(n_ctx, 0)),
        .first = first,
        .last = last,
    };
    e.err_buf[0] = 0;
    if (e.parts != 3 and e.hi <= e.lo) {
        if (err) |p| p.* = "ls_nano: empty layer range (hi <= lo) outside parts=norm";
        return null;
    }
    const h = nano_ls_open(model_path, @intCast(@max(n_ctx, 0)), &e.err_buf, e.err_buf.len) orelse {
        if (err) |p| {
            const src = std.mem.sliceTo(&e.err_buf, 0);
            const heap = std.heap.c_allocator.alloc(u8, src.len + 1) catch return null;
            @memcpy(heap[0..src.len], src);
            heap[src.len] = 0;
            p.* = @ptrCast(heap.ptr);
        }
        return null;
    };
    e.h = h;
    e.n_embd = nano_ls_n_embd(h);
    e.n_vocab = nano_ls_n_vocab(h);
    e.n_layers = nano_ls_n_layers(h);
    e.n_owned = if (e.parts == 3) 0 else e.hi - e.lo;
    if (e.hi > e.n_layers) {
        nano_ls_close(h);
        if (err) |p| p.* = "ls_nano: layer range exceeds model span";
        return null;
    }
    const boxed = std.heap.c_allocator.create(NanoEng) catch {
        nano_ls_close(h);
        if (err) |p| p.* = "alloc failed";
        return null;
    };
    boxed.* = e;
    return @ptrCast(boxed);
}

pub export fn ls_engine_n_embd(e: ?*const ls_engine) u32 {
    const p: *const NanoEng = @ptrCast(@alignCast(e orelse return 0));
    return p.n_embd;
}
pub export fn ls_engine_n_vocab(e: ?*const ls_engine) u32 {
    const p: *const NanoEng = @ptrCast(@alignCast(e orelse return 0));
    return p.n_vocab;
}
pub export fn ls_engine_n_owned(e: ?*const ls_engine) u32 {
    const p: *const NanoEng = @ptrCast(@alignCast(e orelse return 0));
    return p.n_owned;
}

pub export fn ls_engine_set_norm(e: ?*ls_engine, src: ?[*]const f32, n: usize) c_int {
    const p = eng(e);
    if (n != p.n_embd) return -1;
    return nano_ls_set_norm(p.h, src, n);
}

pub export fn ls_engine_get_norm(e: ?*ls_engine, dst: ?[*]f32, n: usize) c_int {
    const p = eng(e);
    if (n != p.n_embd) return -1;
    return nano_ls_get_norm(p.h, dst, n);
}

// The routed stage's unmerged expert sum, handed to the shared stage.
pub export fn ls_engine_set_moe_partial(e: ?*ls_engine, src: ?[*]const f32, n: usize) c_int {
    const p = eng(e);
    if (n != p.n_embd) return -1;
    return nano_ls_set_partial(p.h, src, n);
}

pub export fn ls_engine_get_moe_partial(e: ?*ls_engine, dst: ?[*]f32, n: usize) c_int {
    const p = eng(e);
    if (n != p.n_embd) return -1;
    return nano_ls_get_partial(p.h, dst, n);
}

// Direct engine-level composition hooks (never used by the generic worker):
// one model instance plays every stage, so a split never needs a second
// copy of the weights. The driver then positions every stage itself.
pub export fn ls_engine_set_stage(e: ?*ls_engine, parts: c_int) c_int {
    const p = eng(e);
    if (parts < 0 or parts > 5) {
        p.fail("unknown stage {d}", .{parts});
        return -1;
    }
    if (parts != 3 and p.n_owned == 0) {
        p.fail("stage {d} needs a layer range", .{parts});
        return -1;
    }
    p.stage = @intCast(parts);
    p.switched = true;
    return 0;
}

pub export fn ls_engine_set_position(e: ?*ls_engine, pos: u32) c_int {
    const p = eng(e);
    if (pos > p.n_ctx) {
        p.fail("position {d} past context {d}", .{ pos, p.n_ctx });
        return -1;
    }
    if (p.verify_snapshot != null or p.import_active) {
        p.fail("position is owned by the pending VERIFY or KV import", .{});
        return -1;
    }
    p.pos_base = pos;
    return 0;
}

pub export fn ls_engine_forward(e: ?*ls_engine, cursor: c_int, in: ?*const anyopaque, n_rows: u32, flags: u32, out: ?*anyopaque, logits_out: ?[*]f32) c_int {
    const p = eng(e);
    const S: usize = n_rows;
    const D: usize = p.n_embd;
    const input = in orelse {
        p.fail("null input", .{});
        return -1;
    };
    const dst = out orelse {
        p.fail("null output", .{});
        return -1;
    };
    if (S == 0) return 0;
    if (nano_ls_position(p.h) != p.pos_base and nano_ls_set_position(p.h, p.pos_base) != 0) {
        p.fail("unable to align model cursor for component replay", .{});
        return -1;
    }
    // A snapshot belongs to one VERIFY round: it is where that round rewinds to
    // if the worker trims its rows. So every VERIFY takes its own at its start,
    // replacing the previous round's. Capturing only while none existed left
    // round 1's snapshot in place for the whole session, so a second round
    // rewound to round 1's start and the position stayed owned by a round that
    // had completed.
    if (flags & LSP1_VERIFY != 0) {
        freeSnapshot(&p.verify_snapshot);
        if (!captureSnapshot(p, &p.verify_snapshot, &p.verify_snapshot_pos)) {
            p.fail("VERIFY snapshot failed", .{});
            return -1;
        }
    } else if (flags & LSP1_COMMIT != 0) {
        // A COMMIT ends the round: the worker clears its verify_start here and
        // reopens the engine if it must rewind afterwards, so the snapshot has
        // done its job. Releasing it is what tells a later rewind there is
        // nothing to restore to, and what hands the position back.
        freeSnapshot(&p.verify_snapshot);
    }
    const lo: u32 = if (cursor < 0) p.lo else p.lo + @as(u32, @intCast(cursor));
    const hi: u32 = if (cursor < 0) p.hi else lo + 1;
    const parts = p.stage;
    // Switched mode: the driver positions every stage itself, so only the
    // norm stage emits and the worker position never auto-advances.
    const is_last = if (p.switched) parts == 3 else (p.last or parts == 3) and
        (cursor < 0 or cursor == @as(c_int, @intCast(p.n_owned)) - 1);
    // A first engine embeds a token only for stages that start from the
    // embedding; MLP-like stages read a hidden even at layer 0.
    const embeds = !p.switched or parts == 0 or parts == 1;
    const is_tok = p.first and embeds and (cursor < 0 or cursor == 0);
    const toks: [*]const u32 = @ptrCast(@alignCast(input));
    const hid: [*]const f32 = @ptrCast(@alignCast(input));
    const out_hid: [*]f32 = @ptrCast(@alignCast(dst));
    const out_tok: [*]u32 = @ptrCast(@alignCast(dst));
    var emit_row: usize = std.math.maxInt(usize);
    if (is_last) emit_row = S - 1;
    var r: usize = 0;
    while (r < S) : (r += 1) {
        const pos = p.pos_base + @as(u32, @intCast(r));
        const emit: c_int = if (r == emit_row) 1 else 0;
        var token: c_int = -1;
        if (is_tok) {
            token = @intCast(toks[r]);
        } else if (nano_ls_set_hidden(p.h, hid + r * D, D) != 0) {
            p.fail("hidden upload length mismatch", .{});
            return -1;
        }
        if (nano_ls_step(p.h, pos, token, lo, hi, parts, emit) != 0) {
            const m = nano_ls_last_error(p.h);
            if (m) |q| p.fail("{s}", .{std.mem.span(q)}) else p.fail("nano_ls_step failed", .{});
            return -1;
        }
        if (!is_last and nano_ls_get_hidden(p.h, out_hid + r * D, D) != 0) {
            p.fail("hidden download length mismatch", .{});
            return -1;
        }
    }
    if (is_last) out_tok[0] = nano_ls_argmax(p.h, if (flags & LSP1_SEND_LOGITS != 0) logits_out else null);
    const next_pos = p.pos_base + n_rows;
    if (nano_ls_position(p.h) != next_pos) {
        p.fail("backend cursor diverged: model={d} worker={d}", .{ nano_ls_position(p.h), next_pos });
        return -1;
    }
    if (!p.switched and (cursor < 0 or cursor == @as(c_int, @intCast(p.n_owned)) - 1))
        p.pos_base = next_pos;
    return 0;
}

pub export fn ls_engine_draft(e: ?*ls_engine, anchor: u32, k: u32, out: ?[*]u32) c_int {
    const p = eng(e);
    if (!fullDrafter(p)) {
        p.fail("DRAFT requires a dedicated first+last full-model engine", .{});
        return -1;
    }
    if (p.switched and p.stage != 0) {
        p.fail("DRAFT requires the full-model stage, not stage {d}", .{p.stage});
        return -1;
    }
    const dst = out orelse {
        p.fail("DRAFT null output", .{});
        return -1;
    };
    if (k == 0) {
        p.fail("DRAFT K must be positive", .{});
        return -1;
    }
    if (!captureSnapshot(p, &p.verify_snapshot, &p.verify_snapshot_pos)) {
        p.fail("DRAFT snapshot failed", .{});
        return -1;
    }
    const history = std.heap.c_allocator.alloc(u32, k) catch {
        p.fail("DRAFT history allocation failed", .{});
        return -1;
    };
    if (p.draft_tokens) |old| std.heap.c_allocator.free(old);
    p.draft_tokens = history;
    p.draft_start = p.verify_snapshot_pos;
    history[0] = anchor;
    var next = anchor;
    for (0..k) |i| {
        var emitted: u32 = 0;
        if (ls_engine_forward(e, -1, &next, 1, 0, &emitted, null) != 0) return -1;
        dst[i] = emitted;
        if (i + 1 < k) history[i + 1] = emitted;
        next = emitted;
    }
    return 0;
}

pub export fn ls_engine_rewind(e: ?*ls_engine, keep: u32) u32 {
    const p = eng(e);
    p.last_replay = 0;
    if (!fullDrafter(p) or keep > p.pos_base) return std.math.maxInt(u32);
    if (keep == p.pos_base) return keep;
    const snapshot = p.verify_snapshot orelse return std.math.maxInt(u32);
    if (p.draft_tokens) |history| {
        if (keep >= p.draft_start and keep - p.draft_start <= history.len) {
            if (!restoreSnapshot(p, snapshot, p.draft_start)) {
                p.fail("native rewind restore failed", .{});
                return std.math.maxInt(u32);
            }
            for (history[0 .. keep - p.draft_start]) |token| {
                var emitted: u32 = 0;
                var input = token;
                if (ls_engine_forward(e, -1, &input, 1, 0, &emitted, null) != 0) return std.math.maxInt(u32);
                p.last_replay += 1;
            }
            return keep;
        }
    }
    if (keep < p.verify_snapshot_pos) return std.math.maxInt(u32);
    if (!restoreSnapshot(p, snapshot, p.verify_snapshot_pos)) {
        p.fail("native rewind restore failed", .{});
        return std.math.maxInt(u32);
    }
    return p.verify_snapshot_pos;
}

pub export fn ls_engine_replay_count(e: ?*const ls_engine) u32 {
    const p: *const NanoEng = @ptrCast(@alignCast(e orelse return 0));
    return p.last_replay;
}

pub export fn ls_engine_kv_export(e: ?*ls_engine, desc: ?*ls_kv_desc, dst: ?[*]u8, cap: usize) usize {
    const p = eng(e);
    const q = desc orelse {
        p.fail("KV export: null descriptor", .{});
        return 0;
    };
    if (q.layer >= p.n_layers or q.which > 1) {
        p.fail("KV export: layer outside full model span or invalid selector", .{});
        return 0;
    }
    var actual: ls_kv_desc = undefined;
    if (nano_ls_kv_desc(p.h, q.layer, q.which, &actual) != 0) {
        p.fail("KV export: descriptor rejected", .{});
        return 0;
    }
    q.* = actual;
    // Refuse before the size query too: a non-BF16 buffer has no BF16 byte
    // count, and the caller learns the real dtype from the descriptor.
    if (actual.dtype != LSP1_DTYPE_BF16 or actual.ring_start != 0 or actual.t_live != actual.pos) {
        p.fail("KV export: only dense unwrapped native BF16 is supported (dtype {d})", .{actual.dtype});
        return 0;
    }
    const bytes = checkedBytes(actual) orelse {
        p.fail("KV export: byte length overflow", .{});
        return 0;
    };
    if (dst == null) return bytes;
    if (cap != bytes) {
        p.fail("KV export: exact byte count required", .{});
        return 0;
    }
    const got = nano_ls_kv_export(p.h, q.layer, q.which, dst, cap);
    if (got < 0) {
        p.fail("KV export: synchronized native copy failed", .{});
        return 0;
    }
    return @intCast(got);
}

fn importFail(p: *NanoEng, comptime fmt: []const u8, args: anytype) c_int {
    if (p.import_snapshot) |snapshot| {
        if (!restoreSnapshot(p, snapshot, p.import_snapshot_pos)) {
            p.fail("KV import rollback failed", .{});
            return -1;
        }
    }
    freeSnapshot(&p.import_snapshot);
    p.import_active = false;
    p.import_next_layer = 0;
    p.import_next_which = 0;
    p.import_pos = 0;
    p.fail(fmt, args);
    return -1;
}

pub export fn ls_engine_kv_import(e: ?*ls_engine, desc: ?*const ls_kv_desc, src: ?[*]const u8, n: usize) c_int {
    const p = eng(e);
    const q = desc orelse return importFail(p, "KV import: null descriptor", .{});
    if (!p.import_active and (q.layer != 0 or q.which != 0))
        return importFail(p, "KV import: full ascending model span required", .{});
    if (q.layer != p.import_next_layer or q.which != p.import_next_which)
        return importFail(p, "KV import: unexpected layer/which order", .{});
    if (q.layer >= p.n_layers or q.which > 1)
        return importFail(p, "KV import: layer outside full model span or invalid selector", .{});
    if (q.dtype != LSP1_DTYPE_BF16 or q.ring_start != 0 or q.t_live != q.pos)
        return importFail(p, "KV import: only dense unwrapped native BF16 is supported", .{});
    const bytes = checkedBytes(q.*) orelse return importFail(p, "KV import: byte length overflow", .{});
    if (n != bytes) return importFail(p, "KV import: exact byte count required", .{});
    if (!p.import_active) {
        if (!captureSnapshot(p, &p.import_snapshot, &p.import_snapshot_pos))
            return importFail(p, "KV import: rollback snapshot failed", .{});
        p.import_active = true;
        p.import_next_layer = 0;
        p.import_next_which = 0;
        p.import_pos = q.pos;
    } else if (q.pos != p.import_pos) {
        return importFail(p, "KV import: inconsistent position", .{});
    }
    if (nano_ls_kv_import(p.h, q, src, n) != 0)
        return importFail(p, "KV import: native descriptor or synchronized copy rejected", .{});
    if (q.which == 0) {
        p.import_next_which = 1;
        return 0;
    }
    p.import_next_which = 0;
    p.import_next_layer += 1;
    if (p.import_next_layer != p.n_layers) return 0;
    if (nano_ls_set_position(p.h, p.import_pos) != 0)
        return importFail(p, "KV import: cursor commit failed", .{});
    p.pos_base = p.import_pos;
    p.import_active = false;
    freeSnapshot(&p.import_snapshot);
    freeSnapshot(&p.verify_snapshot);
    return 0;
}

pub export fn ls_engine_last_error(e: ?*const ls_engine) ?[*:0]const u8 {
    const p: *NanoEng = @ptrCast(@alignCast(@constCast(e orelse return null)));
    if (p.err_len == 0) return null;
    p.err_buf[p.err_len] = 0;
    return @ptrCast(&p.err_buf);
}

pub export fn ls_engine_close(e: ?*ls_engine) void {
    const p = eng(e orelse return);
    freeSnapshot(&p.verify_snapshot);
    freeSnapshot(&p.import_snapshot);
    if (p.draft_tokens) |history| std.heap.c_allocator.free(history);
    nano_ls_close(p.h);
    std.heap.c_allocator.destroy(p);
}

pub export fn ls_engine_capabilities() [*:0]const u8 {
    return "engine=nanoattention\n" ++
        "abi=lsp1.1\n" ++
        "engine_bind=libnano_ls.a (forwardPartial C shim)\n" ++
        "cap=layer_range supported\n" ++
        "cap=embed supported\n" ++
        "cap=attn supported\n" ++
        "cap=mlp supported\n" ++
        "cap=stage_switch engine-direct (ls_engine_set_stage + ls_engine_set_position)\n" ++
        "cap=shared_expert absent (generic wire refuses by name; engine-direct norm + routed-sum handoff composes bit-exact vs the intact MLP)\n" ++
        "cap=routed_experts absent (generic wire refuses by name; engine-direct norm handoff composes bit-exact vs the intact MLP)\n" ++
        "cap=norm_tail supported\n" ++
        "cap=lm_head supported\n" ++
        "cap=kv_export supported (native BF16 dense unwrapped only; any other dtype is a named refusal on size query and copy)\n" ++
        "cap=kv_import supported (native BF16 dense unwrapped only; the full span validates before any install)\n" ++
        // Joshua #12960: the serial drafter mechanics are real (#63: DRAFT +
        // transactional rewind, raw-ID gate receipts), but a managed-decode
        // claim needs offered/accepted counters on lossless parity. None
        // exists yet; this flips to supported when the receipt lands.
        "cap=draft stub (serial full-model drafter in tree; managed receipt pending per #12960)\n" ++
        "cap=verify supported (exact snapshot restore after DRAFT, else the pre-verify checkpoint, else the replay sentinel)\n" ++
        "cap=commit_trim full-partial-zero-acceptance\n" ++
        "cap=sample argmax\n" ++
        "cap=hop supported\n" ++
        "wire=hidden [1,S,D] f32; tokens [1,S] u32; argmax [1,1] u32\n";
}
