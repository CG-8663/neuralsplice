import NeuralSplice.Specs.Ring
import NeuralSplice.Proofs.Ring.tie_serial
import NeuralSplice.Proofs.Rollback.accepted_prefix

namespace NeuralSplice.Ring
variable {Tok State : Type}

-- Connect the recurrent state after the scalar step to the actual reference
-- stream, using the accepted-token predicate rather than assuming the prefix.
theorem tie_lossless (step : State → Tok → State) (init : State)
    {r : Cache Tok} {prior draft ref : List Tok} {anchor : Tok} {j : Nat}
    (layout : logical r = prior ++ (anchor :: draft)) (valid : r.budget ≤ r.pending.length)
    (accepted : Rollback.Accepts ref (prior ++ [anchor]) draft j) :
    ((commit r (trimCount (draft.length + 1) j true) true).map logical).map
      (fun kept => step (kept.foldl step init)
        (getElem (anchor :: draft) j (by simpa using Nat.lt_succ_of_le accepted.2.1))) =
    some ((ref.take (prior.length + 1 + j)).foldl step init) := by
  have h := List.prefix_iff_eq_take.mp (Rollback.accepted_prefix accepted)
  rw [List.length_append, List.length_take, Nat.min_eq_left accepted.2.1,
      List.length_append, List.length_singleton] at h
  rw [← h]
  simpa using tie_serial step init (j := j) layout valid (by simpa using Nat.lt_succ_of_le accepted.2.1)

end NeuralSplice.Ring
