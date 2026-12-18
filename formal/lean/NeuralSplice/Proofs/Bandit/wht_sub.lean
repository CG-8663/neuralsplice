import NeuralSplice.Specs.Bandit
import NeuralSplice.Proofs.Bandit.zip_mp
import NeuralSplice.Proofs.Bandit.zip_mm
import NeuralSplice.Proofs.Bandit.wht_len

namespace NeuralSplice.Wht

/-- Linearity over subtraction. -/
theorem wht_sub {k : Nat} {a b : List Int}
    (ha : a.length = 2 ^ k) (hb : b.length = 2 ^ k) :
    wht k (a.zipWith (· - ·) b)
      = (wht k a).zipWith (· - ·) (wht k b) := by
  induction k generalizing a b with
  | zero => rfl
  | succ k ih =>
    have hle : 2 ^ k ≤ 2 ^ (k + 1) := by
      rw [Nat.pow_succ]; exact Nat.le_mul_of_pos_right _ (by decide)
    have hat : (a.take (2 ^ k)).length = 2 ^ k := by
      rw [List.length_take, ha]; exact Nat.min_eq_left hle
    have hab : (a.drop (2 ^ k)).length = 2 ^ k := by
      rw [List.length_drop, ha, Nat.pow_succ, Nat.mul_two, Nat.add_sub_cancel_left]
    have hbt : (b.take (2 ^ k)).length = 2 ^ k := by
      rw [List.length_take, hb]; exact Nat.min_eq_left hle
    have hbb : (b.drop (2 ^ k)).length = 2 ^ k := by
      rw [List.length_drop, hb, Nat.pow_succ, Nat.mul_two, Nat.add_sub_cancel_left]
    simp only [wht, List.take_zipWith, List.drop_zipWith]
    rw [ih hat hbt, ih hab hbb]
    rw [List.zipWith_append (by
      rw [List.length_zipWith, wht_len hat, wht_len hab,
          List.length_zipWith, wht_len hbt, wht_len hbb])]
    congr 1
    · exact zip_mp _ _ _ _
    · exact zip_mm _ _ _ _

end NeuralSplice.Wht
