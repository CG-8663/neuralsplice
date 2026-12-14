//! ABI selftests: the Rust bindings against the real liblsp1 C build, plus
//! the wire codec. Runs on any Linux host (no CUDA) — this is what the repo
//! hygiene gate compiles and runs on x86.
//!
//! `cargo run --bin bare-worker-abi`

use bare_worker::lsp1::{self, Channel};
use bare_worker::wire;
use lsp1::LSP1_DTYPE_U32;
use std::path::Path;

fn wire_dump(out: &Path) -> ! {
    // A synthetic snapshot in the exact wire format: the Python gate parses
    // these bytes to pin the cross-language contract (no CUDA needed).
    let mut s = wire::WireSnapshot::default();
    s.checkpoint_fingerprint = [0x11; 16];
    s.adapter_fingerprint = [0u8; 16];
    s.tap_mode = 2;
    s.tap_layer_ids = vec![4, 13];
    s.pos = 42;
    s.tokens = vec![101, 102, 103];
    s.logits = vec![0.25, -0.5, 1.0];
    s.tensors[0] = vec![vec![1u8, 2], vec![3]];
    s.tensors[1] = vec![vec![4u8; 8]];
    s.tensors[2] = vec![vec![5u8; 32]; 2];
    s.tensors[3] = vec![vec![6u8; 32]; 2];
    s.tensors[4] = vec![vec![7u8; 16]];
    s.tensors[5] = vec![vec![8u8; 4]];
    s.tensors[6] = vec![vec![9u8; 32]];
    s.tensors[7] = vec![vec![10u8; 36]];
    s.drafter_ring = Some(vec![0xAA; 48]);
    std::fs::write(out, wire::encode(&s)).expect("write wire dump");
    std::process::exit(0);
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    if argv.len() >= 3 && argv[1] == "--wire-dump" {
        wire_dump(Path::new(&argv[2]));
    }
    let tmp = std::env::temp_dir().join(format!("bare-abi-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("mktemp");

    // 1. produce/consume round trip through the C implementation.
    let path = tmp.join("chan-u32");
    let producer = Channel::create(&path, "req", 4096, LSP1_DTYPE_U32, 3).expect("create channel");
    assert_eq!(producer.dtype(), LSP1_DTYPE_U32);
    assert_eq!(producer.dtype_size(), 4);
    let consumer = Channel::open(&path, false, 5.0).expect("open channel");

    producer.produce(
        &[1, 0, 0, 0, 2, 0, 0, 0, 9, 0, 0, 0],
        [1, 3, 1],
        lsp1::LSP1_VERIFY,
        false,
    );
    let mut buf = [0u8; 64];
    let rec = consumer.consume(&mut buf, 5.0).expect("consume");
    assert_eq!(rec.shape, [1, 3, 1]);
    assert_eq!(rec.flags & lsp1::LSP1_VERIFY, lsp1::LSP1_VERIFY);
    assert_eq!(&buf[..12], &[1, 0, 0, 0, 2, 0, 0, 0, 9, 0, 0, 0]);

    // 2. EOG packing mirrors lsp1.h bits 16..31.
    let packed = lsp1::pack_eog(lsp1::LSP1_SEND_LOGITS, 3);
    assert_eq!(lsp1::unpack_eog(packed), 3);
    assert_eq!(packed & lsp1::LSP1_SEND_LOGITS, lsp1::LSP1_SEND_LOGITS);

    // 3. session path helpers agree with the C side on both names.
    let dir = lsp1::session_dir("sess-1");
    let p = Channel::channel_path("sess-1", "req");
    assert!(p.to_string_lossy().contains("sess-1"));
    assert!(dir.to_string_lossy().contains("sess-1"));

    // 4. RAII: dropping the producer still lets the consumer channel drop
    //    (each holds its own mapping; close order is irrelevant).
    drop(producer);
    drop(consumer);

    // 5. wire codec round trip (see wire.rs tests for the adversarial cases).
    let mut snap = wire::WireSnapshot::default();
    snap.checkpoint_fingerprint = [1; 16];
    snap.pos = 5;
    snap.tokens = vec![7, 8];
    let back = wire::decode(&wire::encode(&snap)).expect("wire round trip");
    assert_eq!(back, snap);

    std::fs::remove_dir_all(&tmp).ok();
    println!("BARE_ABI_OK");
}
