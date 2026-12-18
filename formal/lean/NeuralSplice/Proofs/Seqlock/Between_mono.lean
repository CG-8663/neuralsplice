import NeuralSplice.Specs.Seqlock

namespace NeuralSplice.Seqlock
variable {D : Type} {a b : Cell D}
variable {t : Trace D} {epoch now : Nat}

theorem Between.mono (h : Between a b) : a.seq ≤ b.seq := by
  induction h with
  | idle => exact Nat.le_refl _
  | step s _ ih => cases s <;> simp at ih <;> omega

end NeuralSplice.Seqlock
