import NeuralSplice.Specs.Rollback

namespace NeuralSplice.Rollback

-- A positive acceptance followed by rejection at a different context.
example : Valid [1, 2, 3] [] [([1, 9], 1), ([9], 0)] := by
  simp [Valid, Accepts, stepCommit, List.prefix_iff_eq_take]

end NeuralSplice.Rollback
