import NeuralSplice.Specs.Seqlock

namespace NeuralSplice.Seqlock

-- The reader can really mix an old issue step and a new expiry/payload.
-- Both timestamps would pass the freshness check; the changed counter rejects it.
example : ∃ r : Trace Nat, r.i.issued = 1 ∧ r.e.expires = 9 ∧ r.v.val = 42 ∧
    (poll r 0 5).1 = none := by
  let old : Cell Nat := ⟨2, 1, 4, 7⟩
  let busy : Cell Nat := ⟨3, 1, 4, 7⟩
  let next : Cell Nat := ⟨3, 5, 9, 42⟩
  let done : Cell Nat := ⟨4, 5, 9, 42⟩
  refine ⟨⟨old, old, next, next, done, .idle old,
    .step (.start old (by decide +revert)) (.step (.body busy (by decide +revert) 5 9 42) (.idle next)),
    .idle next, .step (.publish next (by decide +revert)) (.idle done)⟩, rfl, rfl, rfl, ?_⟩
  simp [poll, old, done]

end NeuralSplice.Seqlock
