//! The no-live-engine stub. Without the `live` feature the binary
//! compiles everywhere (CI, x86 hygiene runs) but refuses to serve: the
//! protocol never runs against a pretending engine.

use crate::{Args, MailboxEngine};

pub struct DeadEngine;

impl DeadEngine {
    pub fn build(_args: &Args, _model_hash: u64) -> Self {
        eprintln!(
            "bare-worker: this build has no live engine (compile with --features live on a \
             GB10 host with the pinned bare-model checkout)"
        );
        std::process::exit(2);
    }
}

impl MailboxEngine for DeadEngine {
    fn resolve_pending(&mut self) {
        unreachable!("the stub refuses to serve")
    }
    fn commit_trim(&mut self, _trim: u32) {
        unreachable!("the stub refuses to serve")
    }
    fn reset_all(&mut self) {
        unreachable!("the stub refuses to serve")
    }
    fn verify_rows(&mut self, _rows: &[u32]) -> Result<Vec<u32>, String> {
        unreachable!("the stub refuses to serve")
    }
    fn draft(&mut self, _anchor: u32, _k: usize) -> Result<Vec<u32>, String> {
        unreachable!("the stub refuses to serve")
    }
    fn greedy(&mut self, _rows: &[u32]) -> Result<u32, String> {
        unreachable!("the stub refuses to serve")
    }
    fn eos_ids(&self) -> &[u32] {
        unreachable!("the stub refuses to serve")
    }
    fn snapshot_wire(&self, _model_hash: u64) -> Result<bare_worker::wire::WireSnapshot, String> {
        unreachable!("the stub refuses to serve")
    }
    fn restore_wire(
        &mut self,
        _snap: &bare_worker::wire::WireSnapshot,
        _model_hash: u64,
    ) -> Result<(), String> {
        unreachable!("the stub refuses to serve")
    }
}
