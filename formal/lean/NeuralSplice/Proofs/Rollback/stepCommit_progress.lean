import NeuralSplice.Specs.Rollback
import NeuralSplice.Proofs.Rollback.stepCommit_shape

namespace NeuralSplice.Rollback

/-- Progress: every accepted step grows the committed output whenever
the bonus token exists. -/
theorem stepCommit_progress {ref vctx p : List Tok} {n : Nat}
    (h : Accepts ref vctx p n) (hroom : vctx.length + n + 1 ≤ ref.length) :
    (stepCommit ref vctx p n).length = vctx.length + n + 1 := by
  rw [stepCommit_shape h, List.length_take]
  exact Nat.min_eq_left hroom

end NeuralSplice.Rollback
