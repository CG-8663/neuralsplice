//! bare-worker: the BARE Qwen4 CUDA engine behind the frozen LSP1 mailbox.
//!
//! Plan 9/10 `bare` (private overlay). One process owns the whole model
//! (GB10, single owner per sequence) and serves the daemon over two LSP1
//! SHM channels; see `protocol.rs` for the record contracts:
//!
//! - FIRST/greedy: u32 tokens `[1,S,1]` -> greedy reply u32 `[1,1,1]`
//! - VERIFY: u32 `[anchor,d1..dK]` `[1,S,1]` -> S ordered argmax ids
//!   `[1,S,1]` (max 8 rows natively; a 9-row block is served by
//!   snapshot + serial decode replay, never clipped). The reply's first
//!   emitted EOG slot (one-based) rides in flags bits 16..31.
//! - DRAFT: u32 `[anchor,K]` `[1,2,1]` -> draft ids `[1,K,1]`
//! - COMMIT: u32 trim -> commits retained = S - trim rows of the last
//!   verify block (trim 0 keeps all pending; UINT32_MAX with RESET
//!   clears all state). COMMIT emits nothing.
//! - EXPORT_KV rides any token record: after that record's token op, the
//!   snapshot serializes onto the separate `--chan-kv` channel.
//!
//! A fresh process started with `--import-kv` consumes that stream (no
//! skip) before serving any suffix; the restore adopts the prefix, so
//! nothing is appended twice. Adapter fingerprints must match; FP8
//! snapshots are refused.
//!
//! The bin compiles everywhere; without the `live` feature (and the
//! configure.sh-rendered bare-model path dep) it refuses to serve rather
//! than pretending. Run from the GB10 host only: the worker refuses a
//! non-device-resident engine (CPU substitution is rejected, not
//! downgraded).

use std::path::{Path, PathBuf};

use bare_worker::protocol::{self, MailboxEngine};
use bare_worker::{lsp1, wire};

use lsp1::{Channel, Record};

const CHANNEL_TIMEOUT_S: f64 = 600.0;

#[derive(Clone)]
struct Args {
    model: PathBuf,
    dflash: PathBuf,
    chan_req: PathBuf,
    chan_res: PathBuf,
    chan_kv: Option<PathBuf>,
    import_kv: Option<PathBuf>,
    ordinal: i32,
    max_seq_len: usize,
    draft_steps: usize,
    fp8_dense: bool,
    w4a16_experts: bool,
    tap_layers: Vec<usize>,
    tap_mode: u8,
    prefill_rows: Option<usize>,
    serial_golden: Option<PathBuf>,
    golden_prompt: Vec<u32>,
    golden_max_new: usize,
}

fn parse_args() -> Args {
    let mut a = Args {
        model: PathBuf::new(),
        dflash: PathBuf::new(),
        chan_req: PathBuf::new(),
        chan_res: PathBuf::new(),
        chan_kv: None,
        import_kv: None,
        ordinal: 0,
        max_seq_len: 16384,
        draft_steps: 4,
        fp8_dense: false,
        w4a16_experts: false,
        tap_layers: Vec::new(),
        tap_mode: 2,
        prefill_rows: None,
        serial_golden: None,
        golden_prompt: Vec::new(),
        golden_max_new: 64,
    };
    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        let arg = argv[i].as_str();
        let mut consumed_value = false;
        let value = || -> String {
            argv.get(i + 1)
                .cloned()
                .unwrap_or_else(|| format!("{arg} needs a value"))
        };
        match arg {
            "--model" => {
                a.model = PathBuf::from(value());
                consumed_value = true;
            }
            "--dflash" => {
                a.dflash = PathBuf::from(value());
                consumed_value = true;
            }
            "--chan-req" => {
                a.chan_req = PathBuf::from(value());
                consumed_value = true;
            }
            "--chan-res" => {
                a.chan_res = PathBuf::from(value());
                consumed_value = true;
            }
            "--chan-kv" => {
                a.chan_kv = Some(PathBuf::from(value()));
                consumed_value = true;
            }
            "--import-kv" => {
                a.import_kv = Some(PathBuf::from(value()));
                consumed_value = true;
            }
            "--ordinal" => {
                a.ordinal = value().parse().expect("--ordinal must be an i32");
                consumed_value = true;
            }
            "--max-seq" => {
                a.max_seq_len = value().parse().expect("--max-seq must be a usize");
                consumed_value = true;
            }
            "--draft-steps" => {
                a.draft_steps = value().parse().expect("--draft-steps must be a usize");
                consumed_value = true;
            }
            "--prefill-rows" => {
                a.prefill_rows = Some(value().parse().expect("--prefill-rows must be a usize"));
                consumed_value = true;
            }
            "--golden-max-new" => {
                a.golden_max_new = value().parse().expect("--golden-max-new must be a usize");
                consumed_value = true;
            }
            "--fp8-dense" => a.fp8_dense = true,
            "--w4a16" => a.w4a16_experts = true,
            "--tap-layers" => {
                a.tap_layers = value()
                    .split(',')
                    .map(|s| s.trim().parse().expect("tap layer must be a usize"))
                    .collect();
                consumed_value = true;
            }
            "--tap-mode" => {
                a.tap_mode = match value().as_str() {
                    "attn_hc_mix_input" => 1,
                    "attn_hc_mix_next" => 2,
                    "stream_mean" => 3,
                    "stream0" => 4,
                    other => panic!("invalid --tap-mode {other:?}"),
                };
                consumed_value = true;
            }
            "--serial-golden" => {
                a.serial_golden = Some(PathBuf::from(value()));
                consumed_value = true;
            }
            "--golden-prompt-file" => {
                let path = value();
                let raw = std::fs::read(&path).expect("cannot read golden prompt file");
                let text = String::from_utf8(raw).expect("golden prompt file must be utf8 ids");
                a.golden_prompt = text
                    .split_whitespace()
                    .map(|s| s.parse().expect("prompt token must be a u32"))
                    .collect();
                consumed_value = true;
            }
            other => panic!("unknown argument {other:?}"),
        }
        if consumed_value {
            i += 1;
        }
        i += 1;
    }
    if a.model.as_os_str().is_empty() || a.dflash.as_os_str().is_empty() {
        panic!("--model and --dflash are required");
    }
    if a.serial_golden.is_none()
        && (a.chan_req.as_os_str().is_empty() || a.chan_res.as_os_str().is_empty())
    {
        panic!("--chan-req and --chan-res are required unless --serial-golden is set");
    }
    a
}

fn model_dir_hash(dir: &Path) -> u64 {
    // FNV-1a over config.json bytes: the immutable model hash the wire
    // header carries and the import side compares.
    let bytes = std::fs::read(dir.join("config.json")).unwrap_or_default();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in &bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn serve(engine: &mut dyn MailboxEngine, args: &Args, model_hash: u64) -> ! {
    let req_path = args.chan_req.clone();
    let req = Channel::open(&req_path, false, CHANNEL_TIMEOUT_S)
        .unwrap_or_else(|| panic!("cannot open request channel {}", req_path.display()));
    let res_path = args.chan_res.clone();
    let res = Channel::open(&res_path, false, CHANNEL_TIMEOUT_S)
        .unwrap_or_else(|| panic!("cannot open reply channel {}", res_path.display()));
    let mut buf = vec![0u8; req.capacity().max(1 << 20) as usize];
    loop {
        let record: Record = match req.consume(&mut buf, CHANNEL_TIMEOUT_S) {
            Some(r) => r,
            None => continue,
        };
        let rows = protocol::bytes_to_tokens(&buf[..(record.shape[1] as usize) * 4]);
        protocol::handle_record(
            engine,
            &record,
            &rows,
            &res,
            args.chan_kv.as_deref(),
            model_hash,
        )
        .unwrap_or_else(|e| panic!("record handling failed: {e}"));
        if record.is_end_of_session() {
            std::process::exit(0);
        }
    }
}

#[cfg(feature = "live")]
mod live;

#[cfg(feature = "live")]
use live::LiveBare as Chosen;

#[cfg(not(feature = "live"))]
mod stub;

#[cfg(not(feature = "live"))]
use stub::DeadEngine as Chosen;

/// --import-kv: consume the wire stream from an existing channel before
/// serving any suffix. No skip: the consumer starts at the channel's
/// first record, which is the snapshot the exporter already wrote.
fn import_kv(engine: &mut dyn MailboxEngine, path: &Path, model_hash: u64) {
    let consumer = Channel::open(path, false, 30.0).expect("open kv channel for import");
    let mut buf = vec![0u8; consumer.capacity().max(1 << 20) as usize];
    let record = consumer
        .consume(&mut buf, CHANNEL_TIMEOUT_S)
        .expect("kv channel carried no stream");
    let mut bytes = buf;
    bytes.truncate(record.shape[1] as usize);
    let snap = wire::decode(&bytes).expect("decode kv wire");
    engine
        .restore_wire(&snap, model_hash)
        .unwrap_or_else(|e| panic!("kv handoff refused: {e}"));
}

/// --serial-golden: the untouched public driver over the same engines,
/// writing the raw id sequence as JSON. This is the parity reference the
/// mailbox path must reproduce token for token.
#[cfg(feature = "live")]
fn serial_golden(args: &Args) -> ! {
    live::serial_golden(args)
}

#[cfg(not(feature = "live"))]
fn serial_golden(_args: &Args) -> ! {
    panic!("--serial-golden needs the live feature and a GB10 host");
}

fn main() {
    let args = parse_args();
    if args.serial_golden.is_some() {
        serial_golden(&args);
    }
    let model_hash = model_dir_hash(&args.model);
    let mut engine = Chosen::build(&args, model_hash);
    if let Some(path) = args.import_kv.as_deref() {
        import_kv(&mut engine, path, model_hash);
    }
    serve(&mut engine, &args, model_hash);
}
