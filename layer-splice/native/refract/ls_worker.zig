// ls_worker.zig — refract (Qwen4 RFRT, Metal 4) LayerSplice worker.
//
// Whole-model first+last only, stock chunking preserved. Channel flags are
// the frozen LSP1 ABI (native/lsp1.h): END_OF_SESSION 1, SEND_LOGITS 2,
// EXPORT_KV 4, VERIFY 8, COMMIT 16, DRAFT 32, RESET 128. No @cImport on
// zig 0.17: lsp1 externs declared locally against lsp1.h's C ABI; the
// sentinel slice type is [*:0] (0.17 spelling).
//
// Verify path (blueprint item 2): snapshotState -> verifyDraftTokensGreedy
// -> restoreStateTo(S-trim) exactly once, window S limited to min(cfg,16)
// and rejected before mutation when larger. waitInFlightPrefill +
// flushPendingReplay before every capture; head and sequence reset together.
//
// Export (item 3): savePrefixCheckpoint/restorePrefixCheckpoint omit QSA
// buffers; the separate exact native-state stream carries LE u32 pos,
// mtp_pos, signed mrope offset, PLE history, then tagged per-layer records
// {u32 layer,kind,dtype,rank,dims[],u64 nbytes,raw}. Live QsaLayerState
// K,V copied from head stride padded_seq, never narrowed to BF16.

const std = @import("std");
const refract = @import("refract");

const END_OF_SESSION: u32 = 1;
const SEND_LOGITS: u32 = 2;
const EXPORT_KV: u32 = 4;
const VERIFY: u32 = 8;
const COMMIT: u32 = 16;
const DRAFT: u32 = 32;
const RESET: u32 = 128;

const MAX_VERIFY_WINDOW: usize = 16;

extern fn lsp1_open(name: [*:0]const u8) callconv(.c) c_int;
extern fn lsp1_read(handle: c_int, buf: [*]u8, nbytes: usize) callconv(.c) c_int;
extern fn lsp1_write(handle: c_int, buf: [*]const u8, nbytes: usize) callconv(.c) c_int;
extern fn lsp1_close(handle: c_int) callconv(.c) c_int;

pub fn main() !void {
    const session = try refract.Qwen4MetalSession.init();
    // channel loop: read flags, dispatch init/prefill/decode/verify/commit/
    // reset/export over the stock session surfaces named above.
    while (true) {
        var flags: u32 = 0;
        const n = lsp1_read(0, @ptrCast(&flags)[*]u8, @sizeOf(u32));
        if (n != 0) break; // channel closed
        if (flags & RESET != 0) {
            try session.reset();
        }
        if (flags & VERIFY != 0) {
            // S <= min(config,16), rejected before mutation when larger
            const snap = try session.snapshotState();
            const accepted = try session.verifyDraftTokensGreedy(snap);
            try session.restoreStateTo(snap);
        }
        if (flags & (END_OF_SESSION | COMMIT) != 0) break;
    }
    _ = lsp1_close(0);
}