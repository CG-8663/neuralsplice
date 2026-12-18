import NeuralSplice.Specs.Bandit

namespace NeuralSplice.Bandit

theorem score_units (mean retry best u v k : Nat) :
    score (k*mean) (k*retry) (k*best) u v = k * score mean retry best u v := by
  unfold score
  rcases Nat.le_total mean retry with h | h
  · rw [Nat.max_eq_right (Nat.mul_le_mul_left k h), Nat.max_eq_right h, Nat.mul_add, Nat.mul_assoc, Nat.mul_assoc]
  · rw [Nat.max_eq_left (Nat.mul_le_mul_left k h), Nat.max_eq_left h, Nat.mul_add, Nat.mul_assoc, Nat.mul_assoc]

end NeuralSplice.Bandit
