import NeuralSplice.Specs.Ring

namespace NeuralSplice.Ring
variable {Tok State : Type}

theorem exact_trim (r : Cache Tok) (t : Nat)
    (valid : r.budget ≤ r.pending.length) (bound : t ≤ (logical r).length) :
    (commit r t true).map logical = some ((logical r).take ((logical r).length - t)) := by
  unfold commit
  split
  · rename_i zero; simp [zero]
  split
  · have len : (logical r).length - t = r.base.length + (r.pending.length - t) := by
      rw [logical, List.length_append]; omega
    rw [len, List.take_add]
    simp [logical]
  · simp [logical] at bound ⊢
    exact bound

end NeuralSplice.Ring
