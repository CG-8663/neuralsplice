import NeuralSplice.Specs.XkvAlign

namespace NeuralSplice.XkvAlign

open NeuralSplice.XkvWire

theorem q8_aligned_covers (n : Nat) (h : n % 32 = 0) :
    payloadBytes .q8_0 1 n 1 = (n / 32) * 34 ∧ (n / 32) * 32 = n := by
  unfold payloadBytes
  simp [h]
  omega

end NeuralSplice.XkvAlign
