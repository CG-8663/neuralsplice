import NeuralSplice.Specs.XkvWire

namespace NeuralSplice.XkvWire

private theorem u16_roundtrip (v : UInt16) :
    readU16LE (UInt8.ofNat (v.toNat % 256)) (UInt8.ofNat ((v.toNat / 256) % 256)) = v := by
  have hv : v.toNat < 65536 := v.toBitVec.isLt
  apply UInt16.toNat_inj.mp
  simp [readU16LE]
  omega

private theorem u32_roundtrip (v : UInt32) :
    readU32LE
      (UInt8.ofNat (v.toNat % 256))
      (UInt8.ofNat ((v.toNat / 256) % 256))
      (UInt8.ofNat ((v.toNat / 65536) % 256))
      (UInt8.ofNat ((v.toNat / 16777216) % 256)) = v := by
  have hv : v.toNat < 4294967296 := v.toBitVec.isLt
  apply UInt32.toNat_inj.mp
  simp [readU32LE]
  omega

private theorem u64_roundtrip (v : UInt64) :
    readU64LE
      (UInt8.ofNat (v.toNat % 256))
      (UInt8.ofNat ((v.toNat / 256) % 256))
      (UInt8.ofNat ((v.toNat / 65536) % 256))
      (UInt8.ofNat ((v.toNat / 16777216) % 256))
      (UInt8.ofNat ((v.toNat / 4294967296) % 256))
      (UInt8.ofNat ((v.toNat / 1099511627776) % 256))
      (UInt8.ofNat ((v.toNat / 281474976710656) % 256))
      (UInt8.ofNat ((v.toNat / 72057594037927936) % 256)) = v := by
  have hv : v.toNat < 18446744073709551616 := v.toBitVec.isLt
  apply UInt64.toNat_inj.mp
  simp [readU64LE]
  omega

theorem header_roundtrip (h : RawHeader) (hm : h.magic.length = 4) :
    parseHeader (encodeHeader h) = some h := by
  cases h with
  | mk magic ftype flags reserved seq crc payloadLen =>
    match magic, hm with
    | [m0, m1, m2, m3], _ =>
      simp only [encodeHeader, writeU16LE, writeU32LE, writeU64LE, List.cons_append,
        List.nil_append, parseHeader, u16_roundtrip, u32_roundtrip, u64_roundtrip]

end NeuralSplice.XkvWire
