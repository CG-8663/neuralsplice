import NeuralSplice.Specs.Ring
import NeuralSplice.Proofs.Ring.exact_trim

namespace NeuralSplice.Ring
variable {Tok State : Type}

theorem retained_rows {r : Cache Tok} {prior batch : List Tok} {n : Nat}
    (layout : logical r = prior ++ batch) (valid : r.budget ≤ r.pending.length)
    (count : n ≤ batch.length) :
    (commit r (batch.length - n) true).map logical = some (prior ++ batch.take n) := by
  rw [exact_trim r _ valid (by rw [layout, List.length_append]; omega),
      layout, List.length_append]
  have len : prior.length + batch.length - (batch.length - n) = prior.length + n := by omega
  rw [len, List.take_add, List.take_left, List.drop_left]

end NeuralSplice.Ring
