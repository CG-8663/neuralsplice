import NeuralSplice.Specs.Rollback

namespace NeuralSplice.Rollback

theorem dedup_no_reapply {seen : List Nat} {s : α} {f : α → α} {stepId : Nat}
    (h : stepId ∈ seen) : verifyDedup seen s f stepId = s := by
  simp [verifyDedup, h]

end NeuralSplice.Rollback
