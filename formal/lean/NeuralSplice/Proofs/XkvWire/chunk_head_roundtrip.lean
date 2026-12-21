import NeuralSplice.Specs.XkvWire

namespace NeuralSplice.XkvWire

private theorem u16_rt (v : UInt16) :
    readU16LE (UInt8.ofNat (v.toNat % 256)) (UInt8.ofNat ((v.toNat / 256) % 256)) = v := by
  have hv : v.toNat < 65536 := v.toBitVec.isLt
  apply UInt16.toNat_inj.mp
  simp [readU16LE]
  omega

private theorem u32_rt (v : UInt32) :
    readU32LE
      (UInt8.ofNat (v.toNat % 256))
      (UInt8.ofNat ((v.toNat / 256) % 256))
      (UInt8.ofNat ((v.toNat / 65536) % 256))
      (UInt8.ofNat ((v.toNat / 16777216) % 256)) = v := by
  have hv : v.toNat < 4294967296 := v.toBitVec.isLt
  apply UInt32.toNat_inj.mp
  simp [readU32LE]
  omega

theorem chunk_head_roundtrip (c : ChunkHead) :
    parseChunkHead (encodeChunkHead c) = some c := by
  cases c with
  | mk layer which res0 res1 tokenStart tokenCount =>
    simp only [encodeChunkHead, writeU16LE, writeU32LE, List.cons_append,
      List.nil_append, parseChunkHead, u16_rt, u32_rt]

end NeuralSplice.XkvWire
