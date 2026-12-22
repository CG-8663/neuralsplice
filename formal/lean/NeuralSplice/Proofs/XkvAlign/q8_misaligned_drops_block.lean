import NeuralSplice.Specs.XkvAlign

namespace NeuralSplice.XkvAlign

open NeuralSplice.XkvWire

theorem q8_misaligned_drops_block (n : Nat) (h : n % 32 ≠ 0) :
    payloadBytes .q8_0 1 n 1 + 34 = ((n + 31) / 32) * 34 ∧
      payloadBytes .q8_0 1 n 1 < ((n + 31) / 32) * 34 := by
  unfold payloadBytes
  simp
  omega

end NeuralSplice.XkvAlign
