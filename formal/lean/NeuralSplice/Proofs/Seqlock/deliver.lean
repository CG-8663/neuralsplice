import NeuralSplice.Specs.Seqlock
import NeuralSplice.Proofs.Seqlock.no_tear

namespace NeuralSplice.Seqlock
variable {D : Type} {a b : Cell D}
variable {t : Trace D} {epoch now : Nat}

/-- Non-vacuity: an initialized, fresh, stable publication is delivered. -/
theorem deliver (ready : t.first.seq ≠ 0) (even : t.first.seq % 2 = 0)
    (same : t.first.seq = t.last.seq) (current : epoch ≤ t.first.issued)
    (started : t.first.issued ≤ now) (alive : now ≤ t.first.expires) :
    (poll t epoch now).1 = some t.first.val := by
  obtain ⟨i, e, v, _⟩ := no_tear even same
  unfold poll
  simp only [← i, ← e, ← v]
  split
  · omega
  split
  · omega
  · rfl

end NeuralSplice.Seqlock
