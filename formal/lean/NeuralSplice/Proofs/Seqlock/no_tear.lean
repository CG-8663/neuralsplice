import NeuralSplice.Specs.Seqlock
import NeuralSplice.Proofs.Seqlock.Between_mono
import NeuralSplice.Proofs.Seqlock.stable_interval

namespace NeuralSplice.Seqlock
variable {D : Type} {a b : Cell D}
variable {t : Trace D} {epoch now : Nat}

theorem no_tear (even : t.first.seq % 2 = 0) (same : t.first.seq = t.last.seq) :
    t.first = t.i ∧ t.first = t.e ∧ t.first = t.v ∧ t.first = t.last := by
  have h₁ := t.hi.mono
  have h₂ := t.he.mono
  have h₃ := t.hv.mono
  have h₄ := t.hl.mono
  have i := stable_interval t.hi even (by omega)
  have e := stable_interval t.he (by omega) (by omega)
  have v := stable_interval t.hv (by omega) (by omega)
  have l := stable_interval t.hl (by omega) (by omega)
  exact ⟨i, i.trans e, i.trans (e.trans v), i.trans (e.trans (v.trans l))⟩

end NeuralSplice.Seqlock
