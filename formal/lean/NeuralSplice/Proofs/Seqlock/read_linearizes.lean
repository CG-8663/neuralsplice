import NeuralSplice.Specs.Seqlock
import NeuralSplice.Proofs.Seqlock.no_tear

namespace NeuralSplice.Seqlock
variable {D : Type} {a b : Cell D}
variable {t : Trace D} {epoch now : Nat}

theorem read_linearizes {value : D} (ok : (poll t epoch now).1 = some value) :
    value = t.first.val ∧ t.first.seq ≠ 0 ∧ t.first.seq % 2 = 0 ∧
    epoch ≤ t.first.issued ∧ t.first.issued ≤ now ∧ now ≤ t.first.expires := by
  unfold poll at ok
  split at ok
  · contradiction
  rename_i ready
  split at ok
  · contradiction
  rename_i fresh
  obtain ⟨i, e, v, _⟩ := no_tear (t := t) (by omega) (by omega)
  simp only [← i, ← e] at fresh
  simp only [← v, Option.some.injEq] at ok
  exact ⟨ok.symm, by omega, by omega, by omega, by omega, by omega⟩

end NeuralSplice.Seqlock
