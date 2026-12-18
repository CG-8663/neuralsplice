import NeuralSplice.Specs.Bandit

namespace NeuralSplice.Bandit

theorem unit_change (k r : Nat) (a : Arm) (p : Bool) :
    observe (scale k a) p (k*r) = scale k (observe a p r) := by
  cases p <;> simp [observe, scale, Nat.mul_add, Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]

end NeuralSplice.Bandit
