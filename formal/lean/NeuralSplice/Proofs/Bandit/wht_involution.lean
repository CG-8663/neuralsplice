import NeuralSplice.Specs.Bandit
import NeuralSplice.Proofs.Bandit.wht_add
import NeuralSplice.Proofs.Bandit.wht_sub
import NeuralSplice.Proofs.Bandit.wht_len
import NeuralSplice.Proofs.Bandit.zip_pair_add
import NeuralSplice.Proofs.Bandit.zip_pair_sub

namespace NeuralSplice.Wht

/-- The involution bound: WHT² = 2^n · id. -/
theorem wht_involution {n : Nat} {xs : List Int} (h : xs.length = 2 ^ n) :
    wht n (wht n xs) = xs.map (· * (2 : Int) ^ n) := by
  induction n generalizing xs with
  | zero => simp [wht]
  | succ k ih =>
    have hle : 2 ^ k ≤ 2 ^ (k + 1) := by
      rw [Nat.pow_succ]; exact Nat.le_mul_of_pos_right _ (by decide)
    have htl : (xs.take (2 ^ k)).length = 2 ^ k := by
      rw [List.length_take, h]; exact Nat.min_eq_left hle
    have hdl : (xs.drop (2 ^ k)).length = 2 ^ k := by
      rw [List.length_drop, h, Nat.pow_succ, Nat.mul_two, Nat.add_sub_cancel_left]
    have hwT : ((wht k (xs.take (2 ^ k))).zipWith (· + ·)
        (wht k (xs.drop (2 ^ k)))).length = 2 ^ k := by
      rw [List.length_zipWith, wht_len htl, wht_len hdl, Nat.min_self]
    have hmap : ∀ l : List Int,
        (l.map (· * (2 : Int) ^ k)).map (2 * ·) = l.map (· * (2 : Int) ^ (k + 1)) := by
      intro l
      rw [List.map_map]
      apply List.map_congr_left
      intro x _
      show 2 * (x * (2 : Int) ^ k) = x * (2 : Int) ^ (k + 1)
      rw [Int.pow_succ]; ac_rfl
    simp only [wht]
    rw [List.take_left' hwT, List.drop_left' hwT]
    rw [wht_add (wht_len htl) (wht_len hdl), wht_sub (wht_len htl) (wht_len hdl)]
    rw [ih htl, ih hdl]
    rw [zip_pair_add (by rw [List.length_map, List.length_map, htl, hdl]),
        zip_pair_sub (by rw [List.length_map, List.length_map, htl, hdl])]
    rw [hmap, hmap, ← List.map_append, List.take_append_drop]

end NeuralSplice.Wht
