import NeuralSplice.Specs.Seqlock

namespace NeuralSplice.Seqlock
variable {D : Type} {a b : Cell D}
variable {t : Trace D} {epoch now : Nat}

/-- Even a stalled writer or a race returns the caller's local policy within
    five reader loads; there is no retry precondition on the writer. -/
theorem fallback_bound (localPolicy : D)
    (bad : t.first.seq = 0 ∨ t.first.seq % 2 = 1 ∨ t.first.seq ≠ t.last.seq ∨
      t.i.issued < epoch ∨ now < t.i.issued ∨ t.e.expires < now) :
    (poll t epoch now).1 = none ∧ (poll t epoch now).1.getD localPolicy = localPolicy ∧
    (poll t epoch now).2 ≤ 5 := by
  unfold poll
  split
  · simp
  split
  · simp
  · omega

end NeuralSplice.Seqlock
