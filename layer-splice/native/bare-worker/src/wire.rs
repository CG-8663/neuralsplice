//! The BARE KV handoff wire format (plan 9/10 `bare`, section 3).
//!
//! Pure functions only: no CUDA, no channels. The daemon-side test drives
//! the same codec, so the export bytes a worker writes are exactly the
//! bytes a fresh consumer parses.
//!
//! Layout (all integers little-endian, the wire is never host-endian
//! dependent on aarch64/x86_64 but every read goes through `from_le`):
//!
//! ```text
//! u32  magic  "KVEX" (0x4558_564b)
//! u32  format 1
//! u8 x 16  checkpoint fingerprint
//! u8 x 16  adapter fingerprint (BASE_ADAPTER = zeros)
//! u32  fp8_dense (0/1)
//! u32  w4a4_experts (0/1)
//! u32  tap_mode
//! u32  tap_len, then u32 x tap_len tap layer ids
//! u64  pos
//! u32  n_tokens, then u32 x n_tokens tokens
//! u32  n_logits, then f32 x n_logits logits
//! u64  n_tensors, then per tensor: u32 kind, u64 nbytes, bytes
//!      kinds in canonical order 0..8:
//!      0 linear_conv_bf16 (u8x layers)
//!      1 linear_ssm_f32
//!      2 qsa_k_bf16
//!      3 qsa_v_bf16
//!      4 qsa_indexer_block_keys_bf16
//!      5 qsa_indexer_raw_tail_bf16
//!      6 ple_token_hist_u32
//!      7 ple_conv_hist_bf16
//!      per tensor the layer count is u32-prefixed, then each layer is
//!      u64-length-prefixed (u64 bytes per layer)
//! u32  has_drafter_ring (0/1); if 1: u64 nbytes, then the canonical
//!      K0,V0,K1,V1,... ring payload (drafter_payload)
//! ```
//!
//! Narrowing is refused by construction: tensors ride as the engine's own
//! bytes (BF16 stays BF16, FP32 stays FP32); there is no FP8 form.

/// Tensor kinds in the fixed export order.
pub const TENSOR_KINDS: [&str; 8] = [
    "linear_conv_bf16",
    "linear_ssm_f32",
    "qsa_k_bf16",
    "qsa_v_bf16",
    "qsa_indexer_block_keys_bf16",
    "qsa_indexer_raw_tail_bf16",
    "ple_token_hist_u32",
    "ple_conv_hist_bf16",
];

pub const MAGIC: u32 = 0x4558_564b;
pub const FORMAT: u32 = 1;
/// Decoder sanity cap: per-tensor layer count an honest engine never
/// exceeds (Qwen4 is 36-80 layers); anything larger is corrupt input.
pub const MAX_WIRE_LAYERS: usize = 1 << 10;

/// One exported state, fully owned (no device pointers, no borrows).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WireSnapshot {
    pub checkpoint_fingerprint: [u8; 16],
    pub adapter_fingerprint: [u8; 16],
    pub fp8_dense: bool,
    pub w4a4_experts: bool,
    pub tap_mode: u8,
    pub tap_layer_ids: Vec<u32>,
    pub pos: u64,
    pub tokens: Vec<u32>,
    pub logits: Vec<f32>,
    /// Per kind (index into [`TENSOR_KINDS`]), per layer bytes.
    pub tensors: [Vec<Vec<u8>>; 8],
    pub drafter_ring: Option<Vec<u8>>,
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Serializes `snap` into the wire bytes.
pub fn encode(snap: &WireSnapshot) -> Vec<u8> {
    let mut o = Vec::new();
    put_u32(&mut o, MAGIC);
    put_u32(&mut o, FORMAT);
    o.extend_from_slice(&snap.checkpoint_fingerprint);
    o.extend_from_slice(&snap.adapter_fingerprint);
    put_u32(&mut o, snap.fp8_dense as u32);
    put_u32(&mut o, snap.w4a4_experts as u32);
    put_u32(&mut o, snap.tap_mode as u32);
    put_u32(&mut o, snap.tap_layer_ids.len() as u32);
    for t in &snap.tap_layer_ids {
        put_u32(&mut o, *t);
    }
    put_u64(&mut o, snap.pos);
    put_u32(&mut o, snap.tokens.len() as u32);
    for t in &snap.tokens {
        put_u32(&mut o, *t);
    }
    put_u32(&mut o, snap.logits.len() as u32);
    for l in &snap.logits {
        put_f32(&mut o, *l);
    }
    put_u64(&mut o, TENSOR_KINDS.len() as u64);
    for (k, layers) in snap.tensors.iter().enumerate() {
        put_u32(&mut o, k as u32);
        put_u32(&mut o, layers.len() as u32);
        for layer in layers {
            put_u64(&mut o, layer.len() as u64);
            o.extend_from_slice(layer);
        }
    }
    match &snap.drafter_ring {
        Some(ring) => {
            put_u32(&mut o, 1);
            put_u64(&mut o, ring.len() as u64);
            o.extend_from_slice(ring);
        }
        None => put_u32(&mut o, 0),
    }
    o
}

fn take_u32(b: &[u8], at: &mut usize) -> Result<u32, String> {
    if *at + 4 > b.len() {
        return Err("wire ends inside a u32".into());
    }
    let mut w = [0u8; 4];
    w.copy_from_slice(&b[*at..*at + 4]);
    *at += 4;
    Ok(u32::from_le_bytes(w))
}

fn take_u64(b: &[u8], at: &mut usize) -> Result<u64, String> {
    if *at + 8 > b.len() {
        return Err("wire ends inside a u64".into());
    }
    let mut w = [0u8; 8];
    w.copy_from_slice(&b[*at..*at + 8]);
    *at += 8;
    Ok(u64::from_le_bytes(w))
}

fn take_f32(b: &[u8], at: &mut usize) -> Result<f32, String> {
    Ok(f32::from_bits(take_u32(b, at)?))
}

fn take_bytes(b: &[u8], at: &mut usize, n: usize) -> Result<Vec<u8>, String> {
    let end = at
        .checked_add(n)
        .ok_or_else(|| "byte block length overflows".to_string())?;
    if end > b.len() {
        return Err("wire ends inside a byte block".into());
    }
    let out = b[*at..end].to_vec();
    *at = end;
    Ok(out)
}

/// Parses wire bytes back into an owned snapshot. Refuses a truncated,
/// wrong-magic, wrong-format or FP8-marked stream ("no narrowing, no FP8
/// until separately covered").
pub fn decode(bytes: &[u8]) -> Result<WireSnapshot, String> {
    let mut at = 0usize;
    if take_u32(bytes, &mut at)? != MAGIC {
        return Err("wire magic mismatch".into());
    }
    if take_u32(bytes, &mut at)? != FORMAT {
        return Err("wire format mismatch".into());
    }
    let mut snap = WireSnapshot::default();
    snap.checkpoint_fingerprint = take_bytes(bytes, &mut at, 16)?.try_into().unwrap();
    snap.adapter_fingerprint = take_bytes(bytes, &mut at, 16)?.try_into().unwrap();
    snap.fp8_dense = take_u32(bytes, &mut at)? != 0;
    if snap.fp8_dense {
        return Err("FP8 snapshots are refused until separately covered".into());
    }
    snap.w4a4_experts = take_u32(bytes, &mut at)? != 0;
    snap.tap_mode = take_u32(bytes, &mut at)? as u8;
    let tap_len = take_u32(bytes, &mut at)? as usize;
    for _ in 0..tap_len {
        snap.tap_layer_ids.push(take_u32(bytes, &mut at)?);
    }
    snap.pos = take_u64(bytes, &mut at)?;
    let n_tokens = take_u32(bytes, &mut at)? as usize;
    for _ in 0..n_tokens {
        snap.tokens.push(take_u32(bytes, &mut at)?);
    }
    let n_logits = take_u32(bytes, &mut at)? as usize;
    for _ in 0..n_logits {
        snap.logits.push(take_f32(bytes, &mut at)?);
    }
    let n_tensors = take_u64(bytes, &mut at)? as usize;
    if n_tensors != TENSOR_KINDS.len() {
        return Err(format!(
            "wire carries {} tensors, expected {}",
            n_tensors,
            TENSOR_KINDS.len()
        ));
    }
    for slot in 0..snap.tensors.len() {
        let kind = take_u32(bytes, &mut at)? as usize;
        if kind != slot {
            return Err(format!(
                "tensor order mismatch: got kind {}, expected {}",
                kind, slot
            ));
        }
        let n_layers = take_u32(bytes, &mut at)? as usize;
        if n_layers > MAX_WIRE_LAYERS {
            return Err(format!("unreasonable layer count {}", n_layers));
        }
        let mut layers = Vec::new();
        for _ in 0..n_layers {
            let n = take_u64(bytes, &mut at)? as usize;
            layers.push(take_bytes(bytes, &mut at, n)?);
        }
        snap.tensors[slot] = layers;
    }
    if take_u32(bytes, &mut at)? != 0 {
        let n = take_u64(bytes, &mut at)? as usize;
        snap.drafter_ring = Some(take_bytes(bytes, &mut at, n)?);
    }
    if at != bytes.len() {
        return Err(format!(
            "trailing bytes after the wire snapshot: {} of {} consumed",
            at,
            bytes.len()
        ));
    }
    Ok(snap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> WireSnapshot {
        let mut s = WireSnapshot::default();
        s.checkpoint_fingerprint = [7; 16];
        s.adapter_fingerprint = [0; 16]; // BASE_ADAPTER_FP: all zeros
        s.fp8_dense = false;
        s.w4a4_experts = false;
        s.tap_mode = 2;
        s.tap_layer_ids = vec![3, 9, 14];
        s.pos = 1337;
        s.tokens = vec![11, 22, 33];
        s.logits = vec![0.5, -1.25, 3.75];
        s.tensors = Default::default();
        s.tensors[0] = vec![vec![1, 2], vec![3]];
        s.tensors[3] = vec![vec![9u8; 16]; 4];
        s.tensors[7] = vec![vec![5u8; 8]; 2];
        s.drafter_ring = Some(vec![42; 24]);
        s
    }

    #[test]
    fn encode_decode_roundtrips_every_field() {
        let s = sample();
        let wire = encode(&s);
        let back = decode(&wire).expect("decode");
        assert_eq!(back, s);
    }

    #[test]
    fn fp8_marks_are_refused() {
        let mut s = sample();
        s.fp8_dense = true;
        let wire = encode(&s);
        assert!(decode(&wire).is_err(), "FP8 must be refused");
    }

    #[test]
    fn truncation_is_refused_not_silently_accepted() {
        let wire = encode(&sample());
        for cut in [4usize, 40, wire.len() / 2, wire.len() - 1] {
            assert!(
                decode(&wire[..cut]).is_err(),
                "truncation at {} must fail",
                cut
            );
        }
        assert!(decode(&[]).is_err());
    }

    #[test]
    fn wrong_magic_and_format_are_refused() {
        let mut wire = encode(&sample());
        wire[0] ^= 0xff;
        assert!(decode(&wire).is_err(), "magic must match");
        let mut wire = encode(&sample());
        wire[4] ^= 0xff;
        assert!(decode(&wire).is_err(), "format must match");
    }

    #[test]
    fn trailing_bytes_after_the_snapshot_are_refused() {
        let mut wire = encode(&sample());
        wire.extend_from_slice(b"trailing-junk");
        assert!(
            decode(&wire).is_err(),
            "a decoder that accepts trailing bytes is not a parser"
        );
        // One extra byte is still trailing data.
        let mut wire = encode(&sample());
        wire.push(0);
        assert!(decode(&wire).is_err());
    }

    #[test]
    fn a_ringless_snapshot_roundtrips() {
        let mut s = sample();
        s.drafter_ring = None;
        let back = decode(&encode(&s)).expect("decode");
        assert_eq!(back, s);
        assert!(back.drafter_ring.is_none());
    }
}
