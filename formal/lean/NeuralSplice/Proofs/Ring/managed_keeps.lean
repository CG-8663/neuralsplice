import NeuralSplice.Specs.Ring
import NeuralSplice.Proofs.Ring.submit_layout

namespace NeuralSplice.Ring
variable {Tok State : Type}

-- The ring covers every managed round without history or replay, and the cache
-- keeps the anchor plus the accepted proposals: the reply's last token is not
-- in it and becomes the next anchor.
theorem managed_keeps (prior : List Tok) (anchor : Tok) {draft : List Tok} {m : Nat}
    (width : draft.length ≤ 7) (accepted : m ≤ draft.length) :
    (commit (submit prior (anchor :: draft)) (draft.length - m) false).map logical =
      some (prior ++ anchor :: draft.take m) := by
  by_cases full : m = draft.length
  · subst full
    simp [commit, (submit_layout prior (anchor :: draft)).1]
  · have shape : submit prior (anchor :: draft) = ⟨prior, anchor :: draft, draft.length⟩ := by
      have rows : 0 < draft.length ∧ draft.length ≤ 7 := by omega
      simp [submit, rows]
    have some_trim : draft.length - m ≠ 0 := by omega
    have ring : draft.length - m < 8 ∧ draft.length - m ≤ draft.length := by omega
    have kept : draft.length + 1 - (draft.length - m) = m + 1 := by omega
    simp [shape, commit, some_trim, ring, logical, kept]

end NeuralSplice.Ring
