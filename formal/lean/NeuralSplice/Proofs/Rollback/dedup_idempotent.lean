import NeuralSplice.Specs.Rollback

namespace NeuralSplice.Rollback

/-- Dedup is idempotent: once the step id is recorded in `seen`, the
same step can be replayed any number of times without re-applying. -/
theorem dedup_idempotent (seen : List Nat) (s : α) (f : α → α) (stepId : Nat) :
    verifyDedup (stepId :: seen) (verifyDedup seen s f stepId) f stepId
      = verifyDedup seen s f stepId := by
  unfold verifyDedup
  by_cases h : stepId ∈ seen <;> simp [h]

end NeuralSplice.Rollback
