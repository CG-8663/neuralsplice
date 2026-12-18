import NeuralSplice.Specs.Boundary

namespace NeuralSplice.Boundary

theorem balance (rows : List Row) (allow : Bool) :
    mass Prod.fst rows = mass (accepted allow) rows + mass (residual allow) rows := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
    cases allow <;> simp [mass, accepted, residual] at * <;> omega

end NeuralSplice.Boundary
