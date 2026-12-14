// ls_nano.zig — nanoattention backend for the generic LayerSplice worker.
//
// Binds libnano_ls.a, the C ABI shim added to the engine checkout by
// nano-ls-partial.patch (src/ls_partial.zig + Model.forwardPartial in
// src/model.zig + the nano_ls build target). The shim owns all engine
// internals; this file owns the lsp1 record loop: row upload/download,
// absolute position bookkeeping (hop-mode component replays), argmax and
// optional fp32 logits for the last/norm stage, and the cut-point manifest.
//
// parts (ls_engine.h): 0=all 1=attn 2=mlp 3=norm 4=shared_expert
//   5=routed_experts. Cut-points actually exercised are advertised via
//   ls_engine_capabilities (capability manifest).
//
// Platform: aarch64 Darwin Metal (nanoattention's only non-CUDA target);
// link LS_BACKEND_LIBS with zig-out/lib/libnano_ls.a and the Metal
// frameworks (see Makefile ls-worker-nanoattention).
//
// No @cImport on zig 0.17: opaque handle + externs declared locally.

const std = @import("std");

const ls_engine = opaque {};
const nano_ls = opaque {};

const LSP1_SEND_LOGITS: u32 = 2;
const LSP1_DTYPE_BF16: u32 = 2;

// Mirrors ls_kv_desc in ls_engine.h (all u32, extern layout).
const ls_kv_desc = extern struct {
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
extern fn nano_ls_n_experts(h: ?*nano_ls) u32;
extern fn nano_ls_set_hidden(h: ?*nano_ls, src: ?[*]const f32, n: usize) void;
extern fn nano_ls_get_hidden(h: ?*nano_ls, dst: ?[*]f32, n: usize) void;
extern fn nano_ls_step(h: ?*nano_ls, pos: u32, token: c_int, lo: u32, hi: u32, parts: u32, emit: c_int) c_int;
extern fn nano_ls_argmax(h: ?*nano_ls, logits_out: ?[*]f32) u32;
extern fn nano_ls_last_error(h: ?*nano_ls) ?[*:0]const u8;
extern fn nano_ls_kv_dims(h: ?*nano_ls, layer: u32, hkv: ?*u32, d: ?*u32, t_live: ?*u32, ring_start: ?*u32, capacity: ?*u32) c_int;
extern fn nano_ls_kv_export(h: ?*nano_ls, layer: u32, which: c_int, dst: ?[*]u8, cap: usize) i64;
extern fn nano_ls_kv_import(h: ?*nano_ls, layer: u32, which: c_int, src: ?[*]const u8, n: usize, hkv: u32, t_live: u32, d: u32) c_int;

const NanoEng = struct {
    h: *nano_ls,
    n_embd: u32 = 0,
    n_vocab: u32 = 0,
    n_owned: u32 = 0,
    lo: u32 = 0,
    hi: u32 = 0,
    parts: u32 = 0,
    first: bool = false,
    last: bool = false,
    /// Absolute position of the next record's row 0. Advances by S after
    /// the tail layer of a pass (cursor <0 or cursor == n_owned-1); hop
    /// mode replays the same positions across component records.
    pos_base: u32 = 0,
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

export fn ls_engine_open(model_path: ?[*:0]const u8, lo: c_int, hi: c_int,
                         parts: c_int, first: bool, last: bool,
                         n_ctx: c_int, err: ?*?[*:0]const u8) ?*ls_engine {
    var e: NanoEng = .{ .h = undefined };
    e.err_buf[0] = 0;
    e.lo = @intCast(@max(lo, 0));
    e.hi = @intCast(@max(hi, 0));
    e.parts = @intCast(@max(parts, 0));
    e.first = first;
    e.last = last;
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
    e.n_owned = if (e.parts == 3) 0 else e.hi - e.lo;
    const alloc = std.heap.c_allocator;
    const boxed = alloc.create(NanoEng) catch {
        nano_ls_close(h);
        if (err) |p| p.* = "alloc failed";
        return null;
    };
    boxed.* = e;
    return @ptrCast(boxed);
}

export fn ls_engine_n_embd(e: ?*const ls_engine) u32 {
    const p: *const NanoEng = @ptrCast(@alignCast(e orelse return 0));
    return p.n_embd;
}
export fn ls_engine_n_vocab(e: ?*const ls_engine) u32 {
    const p: *const NanoEng = @ptrCast(@alignCast(e orelse return 0));
    return p.n_vocab;
}
export fn ls_engine_n_owned(e: ?*const ls_engine) u32 {
    const p: *const NanoEng = @ptrCast(@alignCast(e orelse return 0));
    return p.n_owned;
}

/// Composable cut-point manifest: static cap= lines over
/// the frozen lsp1.h parts codes. routed_experts isolates the routed MoE
/// path via the null shared-expert descriptor slot in the engine patch.

export fn ls_engine_forward(e: ?*ls_engine, cursor: c_int, in: ?*const anyopaque,
                            n_rows: u32, flags: u32, out: ?*anyopaque,
                            logits_out: ?[*]f32) c_int {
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
    // Owned span for this record: the whole range, or one layer per hop.
    const lo: u32 = if (cursor < 0) p.lo else p.lo + @as(u32, @intCast(cursor));
    const hi: u32 = if (cursor < 0) p.hi else lo + 1;
    const is_last = (p.last or p.parts == 3) and
        (cursor < 0 or cursor == @as(c_int, @intCast(p.n_owned)) - 1);
    const is_tok = p.first and (cursor < 0 or cursor == 0);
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
        } else {
            nano_ls_set_hidden(p.h, hid + r * D, D);
        }
        if (nano_ls_step(p.h, pos, token, lo, hi, p.parts, emit) != 0) {
            const m = nano_ls_last_error(p.h);
            if (m) |q| p.fail("{s}", .{std.mem.span(q)}) else
                p.fail("nano_ls_step failed", .{});
            return -1;
        }
        if (!is_last) nano_ls_get_hidden(p.h, out_hid + r * D, D);
    }
    if (is_last) {
        out_tok[0] = nano_ls_argmax(p.h, if (flags & LSP1_SEND_LOGITS != 0) logits_out else null);
    }
    if (cursor < 0 or cursor == @as(c_int, @intCast(p.n_owned)) - 1)
        p.pos_base += n_rows;
    return 0;
}

export fn ls_engine_last_error(e: ?*const ls_engine) ?[*:0]const u8 {
    const p: *NanoEng = @constCast(@ptrCast(@alignCast(e orelse return null)));
    if (p.err_len == 0) return null;
    p.err_buf[p.err_len] = 0;
    return @ptrCast(&p.err_buf);
}

export fn ls_engine_close(e: ?*ls_engine) void {
    const p = eng(e orelse return);
    nano_ls_close(p.h);
    std.heap.c_allocator.destroy(p);
}

/// Two-call KV export: probe (dst NULL) fills the desc and returns the
/// wire byte count; the copy call packs the live ring window as dense
/// BF16 (hkv, t_live, d). The shim refuses bf16-native layers and layers
/// outside the model span, which surfaces here as 0 ("kv export
/// unsupported") rather than a partial copy.
export fn ls_engine_kv_export(e: ?*ls_engine, desc: ?*ls_kv_desc,
                              dst: ?*anyopaque, dst_cap: usize) usize {
    const p = eng(e orelse return 0);
    const d = desc orelse return 0;
    if (nano_ls_kv_dims(p.h, d.layer, &d.hkv, &d.d, &d.t_live,
                        &d.ring_start, &d.capacity) != 0) return 0;
    d.dtype = LSP1_DTYPE_BF16;
    d.pos = d.t_live;
    const r = nano_ls_kv_export(p.h, d.layer, @intCast(d.which),
                                @ptrCast(dst), dst_cap);
    return if (r < 0) 0 else @intCast(r);
}

export fn ls_engine_kv_import(e: ?*ls_engine, desc: ?*const ls_kv_desc,
                              src: ?*const anyopaque, nbytes: usize) c_int {
    const p = eng(e orelse return -1);
    const d = desc orelse return -1;
    return nano_ls_kv_import(p.h, d.layer, @intCast(d.which),
                             @ptrCast(src), nbytes, d.hkv, d.t_live, d.d);
}

export fn ls_engine_capabilities() [*:0]const u8 {
    return "engine=nanoattention\n" ++
        "abi=lsp1.1\n" ++
        "engine_bind=libnano_ls.a (forwardPartial C shim)\n" ++
        "cap=layer_range supported\n" ++
        "cap=embed supported\n" ++
        "cap=attn supported\n" ++
        "cap=mlp supported\n" ++
        "cap=shared_expert supported\n" ++
        "cap=routed_experts supported (MoE layers; dense = mlp)\n" ++
        "cap=norm_tail supported\n" ++
        "cap=lm_head supported\n" ++
        "cap=kv_export supported (bf16 wire, dense unwrapped live-T)\n" ++
        "cap=kv_import supported\n" ++
        "cap=draft_verify absent\n" ++
        "cap=sample argmax\n" ++
        "cap=hop supported\n" ++
        "wire=hidden [1,S,D] f32; tokens [1,S] u32; argmax [1,1] u32\n";
}
