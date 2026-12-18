import NeuralSplice.Specs.Bandit

namespace NeuralSplice.Wht

/-- Butterfly preserves length `2^n`. -/
theorem wht_len {n : Nat} {xs : List Int} (h : xs.length = 2 ^ n) :
    (wht n xs).length = 2 ^ n := by
  induction n generalizing xs with
  | zero => simpa [wht] using h
  | succ k ih =>
    have hle : 2 ^ k ≤ 2 ^ (k + 1) := by
      rw [Nat.pow_succ]; exact Nat.le_mul_of_pos_right _ (by decide)
    have htop : (xs.take (2 ^ k)).length = 2 ^ k := by
      rw [List.length_take, h]; exact Nat.min_eq_left hle
    have hbot : (xs.drop (2 ^ k)).length = 2 ^ k := by
      rw [List.length_drop, h, Nat.pow_succ, Nat.mul_two, Nat.add_sub_cancel_left]
    simp only [wht, List.length_append, List.length_zipWith,
      ih htop, ih hbot, Nat.min_self]
    rw [Nat.pow_succ, Nat.mul_two]

end NeuralSplice.Wht
