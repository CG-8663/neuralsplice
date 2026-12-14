//! Engine-independent mailbox protocol: record dispatch, reply flag
//! masking, EOG packing, EXPORT_KV ordering, pending resolution. Every
//! host compiles and unit-tests this module (scripted engine below); the
//! CUDA engine in the bin's `live` module only implements the trait.

use std::path::Path;

use crate::lsp1::{self, Channel, Record};
use crate::wire;

/// The reply's upper halfword belongs to the responder (EOG slot + reply
/// flags); request-side upper bits never leak into a reply.
pub const REPLY_FLAG_MASK: u32 = 0x0000_FFFF;

/// What the protocol needs from an engine. Implemented by the live CUDA
/// engine (`live` feature) and by the scripted test engine below.
pub trait MailboxEngine {
    /// Any non-COMMIT op resolves the pending block first: finalize all.
    fn resolve_pending(&mut self);
    /// COMMIT(trim): retained = S - trim, resolved exactly once.
    fn commit_trim(&mut self, trim: u32);
    fn reset_all(&mut self);
    /// VERIFY: <= 8 rows natively; a 9-row block by snapshot + serial
    /// replay. Never clips.
    fn verify_rows(&mut self, rows: &[u32]) -> Result<Vec<u32>, String>;
    fn draft(&mut self, anchor: u32, k: usize) -> Result<Vec<u32>, String>;
    /// FIRST/greedy over a row block.
    fn greedy(&mut self, rows: &[u32]) -> Result<u32, String>;
    fn eos_ids(&self) -> &[u32];
    /// EXPORT_KV: the snapshot as a wire snapshot (model hash in).
    fn snapshot_wire(&self, model_hash: u64) -> Result<wire::WireSnapshot, String>;
    /// --import-kv restore: adopt the wire snapshot as the prefix.
    fn restore_wire(&mut self, snap: &wire::WireSnapshot, model_hash: u64) -> Result<(), String>;
}

/// One consumed record's reply behavior. Returns the EXPORT_KV wire bytes
/// when the record carried the flag (always after the token op ran).
/// An end-of-session record returns `None` and the caller exits.
pub fn handle_record(
    engine: &mut dyn MailboxEngine,
    record: &Record,
    rows: &[u32],
    res: &Channel,
    chan_kv: Option<&Path>,
    model_hash: u64,
) -> Result<Option<Vec<u8>>, String> {
    let flags = record.flags;
    if record.is_end_of_session() {
        return Ok(None);
    }

    if flags & lsp1::LSP1_COMMIT != 0 {
        let trim = rows.first().copied().unwrap_or(0);
        if flags & lsp1::LSP1_RESET != 0 || trim == u32::MAX {
            engine.reset_all();
        } else {
            engine.commit_trim(trim);
        }
        // COMMIT emits nothing.
        return Ok(None);
    }

    // EXPORT_KV rides a token record (ABI.md flagged-token forward): the
    // token op below runs first, then the snapshot serializes. Pending
    // rows resolve before the op, so the exported state is never
    // unresolved or over-retained.
    let want_export = flags & lsp1::LSP1_EXPORT_KV != 0;

    if flags & lsp1::LSP1_VERIFY != 0 {
        engine.resolve_pending();
        let argmax = engine.verify_rows(rows)?;
        produce_reply(
            res,
            &argmax,
            engine.eos_ids(),
            flags & !lsp1::LSP1_VERIFY,
            true,
        );
        return export_after(engine, want_export, chan_kv, model_hash);
    }

    if flags & lsp1::LSP1_DRAFT != 0 {
        engine.resolve_pending();
        if rows.len() < 2 {
            return Err("DRAFT needs [anchor, K]".into());
        }
        let drafted = engine.draft(rows[0], rows[1].clamp(1, 8) as usize)?;
        produce_reply(
            res,
            &drafted,
            engine.eos_ids(),
            flags & !lsp1::LSP1_DRAFT,
            true,
        );
        return export_after(engine, want_export, chan_kv, model_hash);
    }

    // FIRST/greedy: plain token ids -> greedy next token.
    engine.resolve_pending();
    let greedy = engine.greedy(rows)?;
    produce_reply(res, &[greedy], engine.eos_ids(), flags, true);
    export_after(engine, want_export, chan_kv, model_hash)
}

fn export_after(
    engine: &mut dyn MailboxEngine,
    want_export: bool,
    chan_kv: Option<&Path>,
    model_hash: u64,
) -> Result<Option<Vec<u8>>, String> {
    if !want_export {
        return Ok(None);
    }
    let kv_path = match chan_kv {
        Some(p) => p,
        None => {
            return Err("EXPORT_KV needs --chan-kv on the worker (flagged record refused)".into())
        }
    };
    let snap = engine.snapshot_wire(model_hash)?;
    let bytes = wire::encode(&snap);
    let producer = Channel::create(
        kv_path,
        "kv",
        bytes.len().max(1 << 20) as u64,
        lsp1::LSP1_DTYPE_U32,
        1,
    )
    .expect("create kv channel");
    producer.produce(
        &bytes,
        [1, bytes.len() as u32, 1],
        lsp1::LSP1_END_OF_SESSION,
        true,
    );
    Ok(Some(bytes))
}

pub fn tokens_to_bytes(tokens: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(tokens.len() * 4);
    for t in tokens {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out
}

pub fn bytes_to_tokens(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

/// First emitted EOG slot (one-based) among `tokens`, or 0.
fn first_eog_slot(tokens: &[u32], eos: &[u32]) -> u32 {
    for (i, t) in tokens.iter().enumerate() {
        if eos.contains(t) {
            return (i + 1) as u32;
        }
    }
    0
}

pub fn produce_reply(res: &Channel, tokens: &[u32], eos: &[u32], request_flags: u32, emit: bool) {
    let eog = first_eog_slot(tokens, eos);
    let out = tokens_to_bytes(tokens);
    // The reply's upper halfword is responder-owned: strip the request's
    // upper bits (VERIFY_PREFIX/STABLE/DRAFT_ADAPTIVE and any stale EOG)
    // before packing this reply's slot; pack_eog also clears before OR.
    let mut flags = request_flags & REPLY_FLAG_MASK;
    if emit && eog != 0 {
        flags = lsp1::pack_eog(flags, eog);
    }
    res.produce(&out, [1, tokens.len() as u32, 1], flags, false);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Scripted engine: fixed reply tables + a call log, so the protocol
    /// contracts (EXPORT ordering, pending resolution, EOG masking, COMMIT
    /// silence, 9-row non-clipping) are assertable on any host.
    #[derive(Default)]
    struct Scripted {
        eos: Vec<u32>,
        log: RefCell<Vec<String>>,
        verify_tables: RefCell<Vec<Vec<u32>>>,
        greedy_values: RefCell<Vec<u32>>,
    }

    impl MailboxEngine for Scripted {
        fn resolve_pending(&mut self) {
            self.log.borrow_mut().push("resolve".into());
        }
        fn commit_trim(&mut self, trim: u32) {
            self.log.borrow_mut().push(format!("commit:{trim}"));
        }
        fn reset_all(&mut self) {
            self.log.borrow_mut().push("reset".into());
        }
        fn verify_rows(&mut self, rows: &[u32]) -> Result<Vec<u32>, String> {
            self.log.borrow_mut().push(format!("verify:{}", rows.len()));
            Ok(self
                .verify_tables
                .borrow_mut()
                .pop()
                .unwrap_or_else(|| rows.iter().map(|r| r.wrapping_add(1000)).collect()))
        }
        fn draft(&mut self, anchor: u32, k: usize) -> Result<Vec<u32>, String> {
            self.log.borrow_mut().push(format!("draft:{anchor}:{k}"));
            Ok(vec![anchor + 1; k])
        }
        fn greedy(&mut self, rows: &[u32]) -> Result<u32, String> {
            self.log.borrow_mut().push(format!("greedy:{}", rows.len()));
            Ok(self.greedy_values.borrow_mut().pop().unwrap_or(rows[0] + 5))
        }
        fn eos_ids(&self) -> &[u32] {
            &self.eos
        }
        fn snapshot_wire(&self, _model_hash: u64) -> Result<wire::WireSnapshot, String> {
            self.log.borrow_mut().push("snapshot".into());
            Ok(wire::WireSnapshot::default())
        }
        fn restore_wire(&mut self, _s: &wire::WireSnapshot, _h: u64) -> Result<(), String> {
            self.log.borrow_mut().push("restore".into());
            Ok(())
        }
    }

    fn drain(res: &Channel) -> Vec<(Vec<u32>, u32)> {
        let mut buf = vec![0u8; 1 << 20];
        let mut out = Vec::new();
        while let Some(record) = res.consume(&mut buf, 0.5) {
            if record.is_end_of_session() {
                break;
            }
            let mut bytes = buf.clone();
            bytes.truncate(record.shape[1] as usize * 4);
            out.push((bytes_to_tokens(&bytes), record.flags));
        }
        out
    }

    /// tmp paths for one req/res channel pair; the reader side is opened
    /// too, mirroring the daemon/worker split.
    fn pair(session: &str) -> (Channel, Channel, Channel, Channel) {
        let dir = lsp1::session_dir(session);
        std::fs::create_dir_all(&dir).expect("session dir");
        let req_path = dir.join("req");
        let res_path = dir.join("res");
        let req_writer = Channel::create(&req_path, "req", 1 << 20, lsp1::LSP1_DTYPE_U32, 1)
            .expect("req writer");
        let res_writer = Channel::create(&res_path, "res", 1 << 20, lsp1::LSP1_DTYPE_U32, 1)
            .expect("res writer");
        let req_reader = Channel::open(&req_path, false, 5.0).expect("req reader");
        let res_reader = Channel::open(&res_path, false, 5.0).expect("res reader");
        (req_writer, req_reader, res_writer, res_reader)
    }

    #[test]
    fn export_kv_rides_after_the_token_op_and_resolves_pending() {
        let session = format!("bw-t-export-{}", std::process::id());
        let (_req, _req_reader, res, _res_reader) = pair(&session);
        let kv_path = lsp1::session_dir(&session).join("kv");
        let mut engine = Scripted {
            eos: vec![7],
            ..Default::default()
        };
        // A verify first (leaves pending rows), then greedy+EXPORT: the log
        // must read resolve -> verify, resolve -> greedy -> snapshot.
        let record = Record {
            shape: [1, 3, 1],
            flags: lsp1::LSP1_VERIFY,
        };
        let export =
            handle_record(&mut engine, &record, &[5, 6, 7], &res, None, 1).expect("verify record");
        assert!(export.is_none());
        let record = Record {
            shape: [1, 1, 1],
            flags: lsp1::LSP1_EXPORT_KV,
        };
        // The daemon consumes each reply before the next record (the
        // channel is single-slot); mirror that here.
        let replies = drain(&res);
        assert_eq!(replies.len(), 1);
        let export = handle_record(&mut engine, &record, &[9], &res, Some(&kv_path), 1)
            .expect("greedy+export record");
        assert!(
            export.is_some(),
            "EXPORT_KV must produce the snapshot bytes"
        );
        assert_eq!(
            engine.log.borrow().clone(),
            vec![
                "resolve".to_string(),
                "verify:3".to_string(),
                "resolve".to_string(),
                "greedy:1".to_string(),
                "snapshot".to_string()
            ]
        );
        let replies = drain(&res);
        assert_eq!(replies.len(), 1);
        assert_eq!(replies[0].1 & 0xffff_0000, 0);
    }

    #[test]
    fn export_kv_without_chan_kv_is_a_hard_error() {
        let session = format!("bw-t-nokv-{}", std::process::id());
        let (_req, _req_reader, res, _res_reader) = pair(&session);
        let mut engine = Scripted::default();
        let record = Record {
            shape: [1, 1, 1],
            flags: lsp1::LSP1_EXPORT_KV,
        };
        assert!(
            handle_record(&mut engine, &record, &[9], &res, None, 1).is_err(),
            "EXPORT_KV without --chan-kv must refuse, not silently drop"
        );
    }

    #[test]
    fn eog_reply_masks_request_upper_bits() {
        let session = format!("bw-t-eog-{}", std::process::id());
        let (_req, _req_reader, res, _res_reader) = pair(&session);
        let mut engine = Scripted {
            eos: vec![77],
            ..Default::default()
        };
        // Greedy that hits EOS; the request carries stale upper-halfword
        // junk (EOG slot 0x1234 where a sender would put reply flags).
        engine.greedy_values.borrow_mut().push(77);
        let flags = 0x1234u32 << lsp1::LSP1_EOG_SHIFT;
        let record = Record {
            shape: [1, 1, 1],
            flags,
        };
        handle_record(&mut engine, &record, &[1], &res, None, 1).expect("greedy record");
        let replies = drain(&res);
        assert_eq!(replies.len(), 1);
        let slot = lsp1::unpack_eog(replies[0].1);
        assert_eq!(
            slot, 1,
            "the EOS token is slot 1; the junk slot never survives"
        );
        assert_eq!(replies[0].1 & !0xffff, slot << lsp1::LSP1_EOG_SHIFT);
    }

    #[test]
    fn commit_emits_nothing_and_reset_clears() {
        let session = format!("bw-t-commit-{}", std::process::id());
        let (req, _req_reader, res, _res_reader) = pair(&session);
        let _ = req;
        let mut engine = Scripted::default();
        let record = Record {
            shape: [1, 1, 1],
            flags: lsp1::LSP1_COMMIT,
        };
        handle_record(&mut engine, &record, &[2], &res, None, 1).expect("commit record");
        assert!(drain(&res).is_empty(), "COMMIT emits nothing");
        let record = Record {
            shape: [1, 1, 1],
            flags: lsp1::LSP1_COMMIT | lsp1::LSP1_RESET,
        };
        handle_record(&mut engine, &record, &[u32::MAX], &res, None, 1).expect("reset record");
        assert_eq!(
            engine.log.borrow().clone(),
            vec!["commit:2".to_string(), "reset".to_string()]
        );
    }

    #[test]
    fn nine_row_verify_returns_nine_rows_not_clipped() {
        let session = format!("bw-t-9-{}", std::process::id());
        let (_req, _req_reader, res, _res_reader) = pair(&session);
        let mut engine = Scripted::default();
        let rows: Vec<u32> = (10..19).collect();
        let out: Vec<u32> = rows.iter().map(|r| r + 1000).collect();
        engine.verify_tables.borrow_mut().push(out);
        let record = Record {
            shape: [1, 9, 1],
            flags: lsp1::LSP1_VERIFY,
        };
        handle_record(&mut engine, &record, &rows, &res, None, 1).expect("9-row record");
        let replies = drain(&res);
        assert_eq!(replies.len(), 1);
        assert_eq!(replies[0].0.len(), 9, "never clipped to 8");
        assert_eq!(
            replies[0].0,
            rows.iter().map(|r| r + 1000).collect::<Vec<u32>>()
        );
    }
}
