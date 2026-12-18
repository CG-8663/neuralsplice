import NeuralSplice.Specs.Rollback

namespace NeuralSplice.Rollback

theorem accepted_prefix {ref vctx p : List Tok} {n : Nat}
    (h : Accepts ref vctx p n) : vctx ++ p.take n <+: ref := by
  obtain ⟨prior, hp, hr, matchesAt⟩ := h
  have eq : p.take n = (ref.drop vctx.length).take n := by
    apply List.ext_getElem
    · simp only [List.length_take, List.length_drop]
      omega
    · intro i hi hj
      have bound : i < n := by simp only [List.length_take] at hi; omega
      have token := matchesAt i bound
      rw [List.getElem?_eq_getElem (by omega), List.getElem?_eq_getElem (by omega)] at token
      rw [List.getElem_take, List.getElem_take, List.getElem_drop]
      exact Option.some.inj token
  rw [eq, List.prefix_iff_eq_take, List.length_append, List.take_add,
      ← List.prefix_iff_eq_take.mp prior]
  simp

end NeuralSplice.Rollback
