import NeuralSplice.Specs.Rollback
import NeuralSplice.Proofs.Rollback.stepCommit_shape

namespace NeuralSplice.Rollback

/-- Lossless: a verify+apply step keeps the committed output a prefix
of the target's greedy output. -/
theorem stepCommit_prefix {ref vctx p : List Tok} {n : Nat}
    (h : Accepts ref vctx p n) : stepCommit ref vctx p n <+: ref := by
  rw [stepCommit_shape h]
  exact List.take_prefix _ _

end NeuralSplice.Rollback
