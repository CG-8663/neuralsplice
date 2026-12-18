import NeuralSplice.Specs.Seqlock
import NeuralSplice.Proofs.Seqlock.Between_mono

namespace NeuralSplice.Seqlock
variable {D : Type} {a b : Cell D}
variable {t : Trace D} {epoch now : Nat}

theorem stable_interval (h : Between a b) (even : a.seq % 2 = 0)
    (same : a.seq = b.seq) : a = b := by
  cases h with
  | idle => rfl
  | step s rest =>
    have bound := rest.mono
    cases s <;> simp at bound <;> omega

end NeuralSplice.Seqlock
