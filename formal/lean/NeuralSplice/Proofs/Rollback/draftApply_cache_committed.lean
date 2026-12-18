import NeuralSplice.Specs.Rollback

namespace NeuralSplice.Rollback

/-- Rollback keeps no uncommitted token: the post-verdict cache is a
prefix of the post-verdict context. -/
theorem draftApply_cache_committed (dctx p : List Tok) (n : Nat) (bonus : Tok) :
    (draftApply dctx p n bonus).2 <+: (draftApply dctx p n bonus).1 := by
  show (dctx ++ p).take (dctx.length + n) <+: dctx ++ p.take n ++ [bonus]
  rw [List.take_add, List.take_left, List.drop_left]
  exact ⟨[bonus], by simp [List.append_assoc]⟩

end NeuralSplice.Rollback
