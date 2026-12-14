// ls_tensorfold.zig — TensorFold (Qwen3.5 Metal) backend for the generic
// LayerSplice worker.
//
// Binds libtf_ls.a, the C ABI shim added to the engine checkout by
// tensorfold-ls-partial.patch (zig/src/ls_partial.zig + fwd.runPartial in
// zig/src/families/qwen3_5/forward.zig + Cache.commitRange in
// zig/src/families/qwen3_5/state.zig + the tf-ls build target). Unlike
// nanoattention's per-row step, TensorFold's forward takes the whole record's
// row batch in one call; the wire tensor is the bf16 residual stream carried
// as fp32 (lossless).
//
// parts (ls_engine.h): 0=all 1=attn(mixer: delta|attention) 2=mlp 3=norm
//   4=shared_expert 5=routed_experts. Qwen3.5 blocks are dense (gate/up/down)
//   so expert parts are refused at open. Stream position lives in the
//   segment cache (cache.len); the shim advances it only when told to —
//   hop-mode component cursors replay the same positions until the tail.
//
// Platform: aarch64 Darwin Metal; link LS_BACKEND_LIBS with
// zig-out/lib/libtf_ls.a and the Metal frameworks (see Makefile
// ls-worker-tensorfold).
//
// No @cImport on zig 0.17: opaque handle + externs declared locally.

const std = @import("std");

const ls_engine = opaque {};
const tf_ls = opaque {};

const LSP1_SEND_LOGITS: u32 = 2;

// shim parts bits (forward.zig PARTS_MIXER/PARTS_MLP)
const PARTS_MIXER: u8 = 1;
const PARTS_MLP: u8 = 2;

extern fn tf_ls_open(dir: ?[*:0]const u8, n_ctx: u32, max_rows: u32) ?*tf_ls;
extern fn tf_ls_close(h: ?*tf_ls) void;
extern fn tf_ls_n_embd(h: ?*tf_ls) u32;
extern fn tf_ls_n_vocab(h: ?*tf_ls) u32;
extern fn tf_ls_n_layers(h: ?*tf_ls) u32;
extern fn tf_ls_n_experts(h: ?*tf_ls) u32;
extern fn tf_ls_reset(h: ?*tf_ls) void;
extern fn tf_ls_set_hidden(h: ?*tf_ls, src: ?[*]const f32, n: usize) void;
extern fn tf_ls_get_hidden(h: ?*tf_ls, dst: ?[*]f32, n: usize) void;
extern fn tf_ls_step(h: ?*tf_ls, tokens: ?[*]const u32, n_rows: u32, lo: u32, hi: u32, parts: u8, emit: c_int, advance: c_int) c_int;
extern fn tf_ls_argmax(h: ?*tf_ls, logits_out: ?[*]f32) u32;
extern fn tf_ls_manifest() [*:0]const u8;
extern fn tf_ls_last_error() [*:0]const u8;

const TfEng = struct {
    h: *tf_ls,
    n_embd: u32 = 0,
    n_vocab: u32 = 0,
    n_owned: u32 = 0,
    max_rows: u32 = 0,
    lo: u32 = 0,
    hi: u32 = 0,
    parts: u32 = 0,
    shim_parts: u8 = 0,
    first: bool = false,
    last: bool = false,
    err_buf: [512]u8 = undefined,
    err_len: usize = 0,

    fn fail(self: *TfEng, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.err_buf, fmt, args) catch return;
        self.err_len = s.len;
    }
};

fn eng(e: ?*ls_engine) *TfEng {
    return @ptrCast(@alignCast(e));
}

export fn ls_engine_open(model_path: ?[*:0]const u8, lo: c_int, hi: c_int,
                         parts: c_int, first: bool, last: bool,
                         n_ctx: c_int, err: ?*?[*:0]const u8) ?*ls_engine {
    var e: TfEng = .{ .h = undefined };
    e.err_buf[0] = 0;
    e.lo = @intCast(@max(lo, 0));
    e.hi = @intCast(@max(hi, 0));
    e.parts = @intCast(@max(parts, 0));
    e.first = first;
    e.last = last;
    // lsp1 parts -> shim mixer/mlp bits; norm-only (3) is an empty-range
    // emit_head stage; expert parts do not exist in Qwen3.5 blocks.
    e.shim_parts = switch (e.parts) {
        0 => PARTS_MIXER | PARTS_MLP,
        1 => PARTS_MIXER,
        2 => PARTS_MLP,
        3 => 0,
        else => {
            if (err) |p| p.* = "ls_tensorfold: shared/routed expert parts are not in Qwen3.5 blocks";
            return null;
        },
    };
    if (e.parts != 3 and e.hi <= e.lo) {
        if (err) |p| p.* = "ls_tensorfold: empty layer range (hi <= lo) outside parts=norm";
        return null;
    }
    // One record == one scratch batch: a chunk would replay the same
    // cache.len window (advance only lands on the tail chunk), so records
    // wider than max_rows are refused, not split.
    e.max_rows = @intCast(@min(@max(n_ctx, 1), 4096));
    const h = tf_ls_open(model_path, @intCast(@max(n_ctx, 0)), e.max_rows) orelse {
        if (err) |p| p.* = @ptrCast(tf_ls_last_error());
        return null;
    };
    e.h = h;
    e.n_embd = tf_ls_n_embd(h);
    e.n_vocab = tf_ls_n_vocab(h);
    e.n_owned = if (e.parts == 3) 0 else e.hi - e.lo;
    const alloc = std.heap.c_allocator;
    const boxed = alloc.create(TfEng) catch {
        tf_ls_close(h);
        if (err) |p| p.* = "alloc failed";
        return null;
    };
    boxed.* = e;
    return @ptrCast(boxed);
}

export fn ls_engine_n_embd(e: ?*const ls_engine) u32 {
    const p: *const TfEng = @ptrCast(@alignCast(e orelse return 0));
    return p.n_embd;
}
export fn ls_engine_n_vocab(e: ?*const ls_engine) u32 {
    const p: *const TfEng = @ptrCast(@alignCast(e orelse return 0));
    return p.n_vocab;
}
export fn ls_engine_n_owned(e: ?*const ls_engine) u32 {
    const p: *const TfEng = @ptrCast(@alignCast(e orelse return 0));
    return p.n_owned;
}

/// Composable cut-point manifest: static cap= lines from
/// the engine shim; callable before open over the frozen lsp1.h ABI.
export fn ls_engine_capabilities() [*:0]const u8 {
    return tf_ls_manifest();
}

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
    const lo: u32 = if (cursor < 0) p.lo else p.lo + @as(u32, @intCast(cursor));
    const hi: u32 = if (cursor < 0) p.hi else lo + 1;
    const is_last = (p.last or p.parts == 3) and
        (cursor < 0 or cursor == @as(c_int, @intCast(p.n_owned)) - 1);
    const is_tok = p.first and (cursor < 0 or cursor == 0);
    const advance: c_int = if (cursor < 0 or cursor == @as(c_int, @intCast(p.n_owned)) - 1) 1 else 0;
    // One batch per record — see open() for why chunking cannot replay.
    const cap: usize = p.max_rows;
    var r: usize = 0;
    if (S > cap) {
        p.fail("ls_tensorfold: record {} rows exceeds scratch batch {}", .{ S, cap });
        return -1;
    }
    while (r < S) {
        const rows: u32 = @intCast(@min(cap, S - r));
        const last_chunk = (r + rows == S);
        const toks: ?[*]const u32 = if (is_tok) @ptrCast(@alignCast(input)) else null;
        if (!is_tok) {
            const hid: [*]const f32 = @ptrCast(@alignCast(input));
            tf_ls_set_hidden(p.h, hid + r * D, rows * D);
        }
        const emit: c_int = if (is_last and last_chunk) 1 else 0;
        if (tf_ls_step(p.h, if (toks) |t| t + r else null, rows, lo, hi, p.shim_parts, emit, if (last_chunk) advance else 0) != 0) {
            p.fail("{s}", .{std.mem.span(tf_ls_last_error())});
            return -1;
        }
        if (!is_last) {
            const out_hid: [*]f32 = @ptrCast(@alignCast(dst));
            tf_ls_get_hidden(p.h, out_hid + r * D, rows * D);
        }
        r += rows;
    }
    if (is_last) {
        const out_tok: [*]u32 = @ptrCast(@alignCast(dst));
        out_tok[0] = tf_ls_argmax(p.h, if (flags & LSP1_SEND_LOGITS != 0) logits_out else null);
    }
    return 0;
}

export fn ls_engine_draft(e: ?*ls_engine, anchor: u32, k: u32, out: ?[*]u32) c_int {
    const p = eng(e);
    _ = anchor;
    _ = k;
    _ = out;
    // A missing MTP head is unsupported. Do not self-draft from the target head.
    p.fail("draft unsupported: MTP head absent", .{});
    return -1;
}

export fn ls_engine_last_error(e: ?*const ls_engine) ?[*:0]const u8 {
    const p: *TfEng = @constCast(@ptrCast(@alignCast(e orelse return null)));
    if (p.err_len == 0) return null;
    p.err_buf[p.err_len] = 0;
    return @ptrCast(&p.err_buf);
}

export fn ls_engine_close(e: ?*ls_engine) void {
    const p = eng(e orelse return);
    tf_ls_close(p.h);
    std.heap.c_allocator.destroy(p);
}
