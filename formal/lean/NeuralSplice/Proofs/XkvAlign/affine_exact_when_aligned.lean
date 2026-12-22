import NeuralSplice.Specs.XkvAlign

namespace NeuralSplice.XkvAlign

open NeuralSplice.XkvWire

theorem affine_exact_when_aligned (n g bits sb : Nat)
    (hg : g ≠ 0) (hmod : n % g = 0) (hbits : (n * bits) % 8 = 0) :
    payloadBytes (.mlxAffine g bits sb) 1 n 1 = (n * bits) / 8 + 2 * (n / g) * sb ∧
      n % g = 0 ∧ (n * bits) % 8 = 0 := by
  unfold payloadBytes
  have : 0 < g := by omega
  simp [hmod, hbits]

end NeuralSplice.XkvAlign
