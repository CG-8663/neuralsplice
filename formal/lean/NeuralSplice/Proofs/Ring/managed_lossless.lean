import NeuralSplice.Specs.Ring
import NeuralSplice.Proofs.Ring.managed_keeps
import NeuralSplice.Proofs.Rollback.accepted_prefix

namespace NeuralSplice.Ring
variable {Tok State : Type}

-- With the acceptance rule of Rollback, what a managed round leaves in the
-- cache is a prefix of the target's own greedy stream.
theorem managed_lossless {ref prior draft : List Tok} {anchor : Tok} {m : Nat}
    (width : draft.length ≤ 7)
    (accepted : Rollback.Accepts ref (prior ++ [anchor]) draft m) :
    ∃ kept, (commit (submit prior (anchor :: draft)) (draft.length - m) false).map logical
        = some kept ∧ kept <+: ref := by
  refine ⟨prior ++ anchor :: draft.take m, managed_keeps prior anchor width accepted.2.1, ?_⟩
  simpa using Rollback.accepted_prefix accepted

end NeuralSplice.Ring
