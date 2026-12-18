import NeuralSplice.Specs.Rollback
import NeuralSplice.Proofs.Rollback.stepCommit_prefix

namespace NeuralSplice.Rollback

theorem run_lossless {ref : List Tok} (steps : List (List Tok × Nat))
    (init : List Tok) (hinit : init <+: ref) (hacc : Valid ref init steps) :
    steps.foldl (fun ctx ⟨p, n⟩ => stepCommit ref ctx p n) init <+: ref := by
  induction steps generalizing init with
  | nil => exact hinit
  | cons st rest ih =>
    obtain ⟨p, n⟩ := st
    exact ih _ (stepCommit_prefix hacc.1) hacc.2

end NeuralSplice.Rollback
