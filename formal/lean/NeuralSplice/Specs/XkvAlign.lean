import NeuralSplice.Specs.XkvWire

/- Bounds and alignment transferred from xkv/wire.py and oecp/c/oecp_shm.c.

   wire.py `payload_bytes` truncates q8_0 (`n // 32 * 34`) and mlx-affine
   (`n * bits // 8`, `n // group_size`). A faithful chunk is the aligned case.
   Accepted TOKENS frames are a whole number of little-endian u32 ids
   (`payload.length % 4 != 0` is rejected).

   oecp_shm.c `validate_mapped_header` refuses a directory that is not
   cache-line aligned, a data offset that is not page aligned, or a directory
   that does not fit strictly before the data region. `align_up` is the
   power-of-two form of the division used here; the C scaffold checks they
   agree on the constants the header actually uses. -/
namespace NeuralSplice.XkvAlign

open NeuralSplice.XkvWire

def alignUp (v a : Nat) : Nat :=
  (v + (a - 1)) / a * a

/-- Same inequalities as `validate_mapped_header`, without the CRC/magic checks. -/
def regionBoundsOk (fileSize maxSlots regionSize dirOffset dataOffset dataCap
    page cacheLine slotBytes dirMin : Nat) : Prop :=
  fileSize ≥ page ∧ regionSize ≥ page ∧ regionSize ≤ fileSize ∧
  maxSlots ≠ 0 ∧
  dirOffset % cacheLine = 0 ∧ dirOffset ≥ dirMin ∧
  dataOffset % page = 0 ∧ dataOffset ≥ page ∧
  dataOffset ≤ regionSize ∧ dirOffset ≤ dataOffset ∧
  maxSlots * slotBytes ≤ dataOffset - dirOffset ∧
  dataCap = regionSize - dataOffset

def Claims.tokens_word_aligned {cfg : StreamConfig} {st st' : RecState}
    {hdr : RawHeader} {payload : List UInt8}
    (hft : hdr.ftype = FType.tokens.toUInt8)
    (ok : stepFrame cfg st hdr payload = .ok st') : Prop :=
  payload.length % 4 = 0 ∧
    (payload.length / 4 = 0 ∨ payload.length / 4 = cfg.nTokens)

def Claims.q8_aligned_covers (n : Nat) (h : n % 32 = 0) : Prop :=
  payloadBytes .q8_0 1 n 1 = (n / 32) * 34 ∧ (n / 32) * 32 = n

def Claims.q8_misaligned_drops_block (n : Nat) (h : n % 32 ≠ 0) : Prop :=
  payloadBytes .q8_0 1 n 1 + 34 = ((n + 31) / 32) * 34 ∧
    payloadBytes .q8_0 1 n 1 < ((n + 31) / 32) * 34

def Claims.affine_exact_when_aligned (n g bits sb : Nat)
    (hg : g ≠ 0) (hmod : n % g = 0) (hbits : (n * bits) % 8 = 0) : Prop :=
  payloadBytes (.mlxAffine g bits sb) 1 n 1 = (n * bits) / 8 + 2 * (n / g) * sb ∧
    n % g = 0 ∧ (n * bits) % 8 = 0

def Claims.align_up_idempotent (v a : Nat) (ha : 0 < a) (h : v % a = 0) : Prop :=
  alignUp v a = v ∧ alignUp v a % a = 0

def Claims.region_bounds_separate
    (fileSize maxSlots regionSize dirOffset dataOffset dataCap page cacheLine slotBytes dirMin : Nat)
    (h : regionBoundsOk fileSize maxSlots regionSize dirOffset dataOffset dataCap
      page cacheLine slotBytes dirMin) : Prop :=
  dirOffset + maxSlots * slotBytes ≤ dataOffset ∧
    dataOffset + dataCap = regionSize ∧
    dataOffset ≤ fileSize

end NeuralSplice.XkvAlign
