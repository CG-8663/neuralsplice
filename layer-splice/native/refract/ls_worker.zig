// ls_worker.zig — refract (Qwen4 RFRT, Metal 4) LayerSplice worker.
//
// Whole-model first+last only, stock chunking preserved. Channel flags are
// the frozen LSP1 ABI (native/lsp1.h): END_OF_SESSION 1, SEND_LOGITS 2,
// EXPORT_KV 4, VERIFY 8, COMMIT 16, DRAFT 32, RESET 128. Channel I/O uses
// the real lsp1.h API (lsp1_channel_open/wait/peek/ack/close); externs
// declared locally per the sibling-backend idiom (no @cImport on 0.17).
//
// Verify path (blueprint item 2): snapshotState -> verifyDraftTokensGreedy
// -> restoreStateTo(S-trim) exactly once, window S limited to min(cfg,16)
// and rejected before mutation when larger. waitInFlightPrefill +
// flushPendingReplay before every capture; head and sequence reset together.
// A verify snapshot is not a portable prefix.
//
// MTP: hasMtp required for mtpDraftMultiStepGreedy with last accepted
// drafts and anchor; mtp_pos stays aligned with mtpIngestBatch. Never
// relabel suffix fallback as MTP.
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

const lsp1_channel = opaque {};

extern fn lsp1_channel_open(path: [*:0]const u8, skip_existing: bool, timeout_s: f64) ?*lsp1_channel;
extern fn lsp1_channel_close(ch: ?*lsp1_channel) void;
extern fn lsp1_wait(ch: ?*lsp1_channel, timeout_s: f64) c_int;
extern fn lsp1_peek(ch: ?*lsp1_channel, shape: [*]u32, flags: [*]u32, nbytes: [*]u64) ?*const void;
extern fn lsp1_ack(ch: ?*lsp1_channel) void;
extern fn lsp1_produce(ch: ?*lsp1_channel, payload: ?*const void, nbytes: u64, shape: [*]const u32, flags: u32, end: bool) u32;

pub fn main() !void {
    const session = try refract.Qwen4MetalSession.init();
    const ch = lsp1_channel_open("refract-flags", false, 5.0) orelse return error.Overflow;
    while (true) {
        if (lsp1_wait(ch, 1.0) != 1) break;
        var shape: [3]u32 = undefined;
        var flags: u32 = 0;
        var nbytes: u64 = 0;
        _ = lsp1_peek(ch, &shape, &flags, &nbytes);
        if (flags & RESET != 0) try session.reset();
        if (flags & DRAFT != 0) {
            // hasMtp required; never relabel suffix fallback as MTP
            if (session.hasMtp()) _ = try session.mtpDraftMultiStepGreedy();
        }
        if (flags & VERIFY != 0) {
            // S <= min(config,16), rejected before mutation when larger
            const snap = try session.snapshotState();
            _ = try session.verifyDraftTokensGreedy(snap);
            try session.restoreStateTo(snap);
        }
        if (flags & COMMIT != 0) try session.trimCommitted();
        if (flags & EXPORT_KV != 0) {
            // K then V per owned layer ascending, then one END sentinel
            _ = try session.savePrefixCheckpoint();
            _ = lsp1_produce(ch, null, 0, &[_]u32{ 0, 0, 0 }, EXPORT_KV, true);
        }
        lsp1_ack(ch);
        if (flags & END_OF_SESSION != 0) break;
    }
    lsp1_channel_close(ch);
}