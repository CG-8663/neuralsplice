import NeuralSplice.Specs.XkvWire

namespace NeuralSplice.XkvWire

-- Empty CRC-32 vector is 0; full payload CRC-32 parity is differentially verified
-- against zlib.crc32 via XkvWireOracle.lean in xkv-bridge/tests/unit/test_wire_lean_diff.py.
example : crc32 [] = 0 := by decide

private def emptyCfg : StreamConfig :=
  { nLayer := 1, nHeadKv := 1, headDim := 2, headDimV := 2, nTokens := 0, wireStart := 0
    kFmt := .f16, vFmt := .f16 }

private def mkEmptyFrame (ft : UInt8) (flags : UInt8) (res : UInt16) (seq : UInt32) : List UInt8 :=
  encodeHeader {
    magic := magicBytes, ftype := ft, flags := flags, reserved := res,
    seq := seq, crc := 0, payloadLen := 0
  }

private def validEmptyStream : List UInt8 :=
  mkEmptyFrame 1 0 0 0 ++ mkEmptyFrame 2 0 0 1 ++ mkEmptyFrame 4 0 0 2

-- Valid zero-token stream (DESC · TOKENS · END) accepted by decide.
example : (recognize emptyCfg validEmptyStream).isOk = true := by decide

-- Adversarial smuggling streams rejected by decide:
-- 1. Unknown ftype = 99
example : (recognize emptyCfg (mkEmptyFrame 99 0 0 0)).isOk = false := by decide
-- 2. Non-zero flags
example : (recognize emptyCfg (mkEmptyFrame 1 1 0 0 ++ mkEmptyFrame 4 0 0 1)).isOk = false := by decide
-- 3. Non-zero reserved
example : (recognize emptyCfg (mkEmptyFrame 1 0 1 0 ++ mkEmptyFrame 4 0 0 1)).isOk = false := by decide
-- 4. Duplicate TOKENS
example : (recognize emptyCfg (
  mkEmptyFrame 1 0 0 0 ++ mkEmptyFrame 2 0 0 1 ++ mkEmptyFrame 2 0 0 2 ++ mkEmptyFrame 4 0 0 3)).isOk = false := by decide
-- 5. Non-monotonic seq (jumps 0 -> 2)
example : (recognize emptyCfg (
  mkEmptyFrame 1 0 0 0 ++ mkEmptyFrame 4 0 0 2)).isOk = false := by decide
-- 6. Single trailing byte after END
example : (recognize emptyCfg (validEmptyStream ++ [0x00])).isOk = false := by decide
-- 7. Truncated stream (missing END)
example : (recognize emptyCfg (mkEmptyFrame 1 0 0 0)).isOk = false := by decide
-- 8. Late TOKENS after body (step-level automaton negative control)
example : (stepFrame emptyCfg { RecState.init with seq := 2, haveDesc := true, sawBody := true }
  { magic := magicBytes, ftype := 2, flags := 0, reserved := 0, seq := 2, crc := 0, payloadLen := 0 }
  []).isOk = false := by decide
-- 9. Oversized payload_len exceeding pre-read cap
example : (checkHeader maxDescriptorBytes 0
  { magic := magicBytes, ftype := 1, flags := 0, reserved := 0, seq := 0, crc := 0,
    payloadLen := UInt64.ofNat (maxDescriptorBytes + 1) }).isOk = false := by decide

end NeuralSplice.XkvWire
