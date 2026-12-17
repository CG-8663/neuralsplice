/- Exact arithmetic model of the Neural Reflex per-pull updates, not an f32
   rounding, regret or action-selection theorem. Reward and mass use a common
   denominator. The log/sqrt factor depends on masses only; treat that factor
   as an arbitrary fixed rational when changing the reward unit. -/
namespace NeuralSplice.Bandit

structure Arm where
  reward : Nat
  mass : Nat
  den : Nat

def observe (a : Arm) (pulled : Bool) (r : Nat) : Arm :=
  if pulled then ⟨9*a.reward + 10*a.den*r, 9*a.mass + 10*a.den, 10*a.den⟩ else a

def scale (k : Nat) (a : Arm) : Arm := ⟨k*a.reward, a.mass, a.den⟩

theorem idle (a : Arm) (r : Nat) : observe a false r = a := rfl

theorem unit_change (k r : Nat) (a : Arm) (p : Bool) :
    observe (scale k a) p (k*r) = scale k (observe a p r) := by
  cases p <;> simp [observe, scale, Nat.mul_add, Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]

/-- With a common score denominator, scale both the measured rate and retry
    floor, and the best rate used in the exploration bonus. -/
def score (mean retry best u v : Nat) := max mean retry * v + best * u

theorem score_units (mean retry best u v k : Nat) :
    score (k*mean) (k*retry) (k*best) u v = k * score mean retry best u v := by
  unfold score
  rcases Nat.le_total mean retry with h | h
  · rw [Nat.max_eq_right (Nat.mul_le_mul_left k h), Nat.max_eq_right h, Nat.mul_add, Nat.mul_assoc, Nat.mul_assoc]
  · rw [Nat.max_eq_left (Nat.mul_le_mul_left k h), Nat.max_eq_left h, Nat.mul_add, Nat.mul_assoc, Nat.mul_assoc]

/-- Regime shift halves both weights, preserving their ratio. -/
def shift (a : Arm) : Arm := { a with den := 2*a.den }
theorem shift_mean (a : Arm) : (shift a).reward * a.mass = a.reward * (shift a).mass := rfl

end NeuralSplice.Bandit

namespace NeuralSplice.Wht

/-- Unnormalized Walsh-Hadamard butterfly over `2^n` Int samples. -/
def wht : Nat → List Int → List Int
  | 0, xs => xs
  | (k+1), xs =>
    (wht k (xs.take (2 ^ k))).zipWith (· + ·) (wht k (xs.drop (2 ^ k)))
      ++ (wht k (xs.take (2 ^ k))).zipWith (· - ·) (wht k (xs.drop (2 ^ k)))

/-- Pointwise: (x1+y1)+(x2+y2) = (x1+x2)+(y1+y2). -/
theorem zip_pp (x1 y1 x2 y2 : List Int) :
    (x1.zipWith (· + ·) y1).zipWith (· + ·) (x2.zipWith (· + ·) y2)
      = (x1.zipWith (· + ·) x2).zipWith (· + ·) (y1.zipWith (· + ·) y2) := by
  apply List.ext_getElem?; intro i
  simp only [List.getElem?_zipWith]
  cases x1[i]? <;> cases y1[i]? <;> cases x2[i]? <;> cases y2[i]? <;>
    simp_all <;> omega

/-- Pointwise: (x1+y1)-(x2+y2) = (x1-x2)+(y1-y2). -/
theorem zip_pm (x1 y1 x2 y2 : List Int) :
    (x1.zipWith (· + ·) y1).zipWith (· - ·) (x2.zipWith (· + ·) y2)
      = (x1.zipWith (· - ·) x2).zipWith (· + ·) (y1.zipWith (· - ·) y2) := by
  apply List.ext_getElem?; intro i
  simp only [List.getElem?_zipWith]
  cases x1[i]? <;> cases y1[i]? <;> cases x2[i]? <;> cases y2[i]? <;>
    simp_all <;> omega

/-- Pointwise: (x1-y1)+(x2-y2) = (x1+x2)-(y1+y2). -/
theorem zip_mp (x1 y1 x2 y2 : List Int) :
    (x1.zipWith (· - ·) y1).zipWith (· + ·) (x2.zipWith (· - ·) y2)
      = (x1.zipWith (· + ·) x2).zipWith (· - ·) (y1.zipWith (· + ·) y2) := by
  apply List.ext_getElem?; intro i
  simp only [List.getElem?_zipWith]
  cases x1[i]? <;> cases y1[i]? <;> cases x2[i]? <;> cases y2[i]? <;>
    simp_all <;> omega

/-- Pointwise: (x1-y1)-(x2-y2) = (x1-x2)-(y1-y2). -/
theorem zip_mm (x1 y1 x2 y2 : List Int) :
    (x1.zipWith (· - ·) y1).zipWith (· - ·) (x2.zipWith (· - ·) y2)
      = (x1.zipWith (· - ·) x2).zipWith (· - ·) (y1.zipWith (· - ·) y2) := by
  apply List.ext_getElem?; intro i
  simp only [List.getElem?_zipWith]
  cases x1[i]? <;> cases y1[i]? <;> cases x2[i]? <;> cases y2[i]? <;>
    simp_all <;> omega

/-- Pointwise: (a+b)+(a-b) = 2a (needs equal lengths). -/
theorem zip_pair_add {a b : List Int} (hlen : a.length = b.length) :
    (a.zipWith (· + ·) b).zipWith (· + ·) (a.zipWith (· - ·) b)
      = a.map (2 * ·) := by
  apply List.ext_getElem?; intro i
  simp only [List.getElem?_zipWith, List.getElem?_map]
  cases ha : a[i]? with
  | none => simp
  | some x =>
    have hai : i < a.length := by
      have h0 : ¬(a.length ≤ i) := fun hle => by
        rw [List.getElem?_eq_none hle] at ha; simp at ha
      omega
    have hbi : i < b.length := hlen ▸ hai
    rw [List.getElem?_eq_getElem hbi]
    simp; omega

/-- Pointwise: (a+b)-(a-b) = 2b (needs equal lengths). -/
theorem zip_pair_sub {a b : List Int} (hlen : a.length = b.length) :
    (a.zipWith (· + ·) b).zipWith (· - ·) (a.zipWith (· - ·) b)
      = b.map (2 * ·) := by
  apply List.ext_getElem?; intro i
  simp only [List.getElem?_zipWith, List.getElem?_map]
  cases ha : a[i]? with
  | none =>
    have hb : b[i]? = none :=
      List.getElem?_eq_none (hlen ▸ List.getElem?_eq_none_iff.mp ha)
    rw [hb]; simp
  | some x =>
    have hai : i < a.length := by
      have h0 : ¬(a.length ≤ i) := fun hle => by
        rw [List.getElem?_eq_none hle] at ha; simp at ha
      omega
    have hbi : i < b.length := hlen ▸ hai
    rw [List.getElem?_eq_getElem hbi]
    simp; omega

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

/-- Linearity over addition. -/
theorem wht_add {k : Nat} {a b : List Int}
    (ha : a.length = 2 ^ k) (hb : b.length = 2 ^ k) :
    wht k (a.zipWith (· + ·) b)
      = (wht k a).zipWith (· + ·) (wht k b) := by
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
    · exact zip_pp _ _ _ _
    · exact zip_pm _ _ _ _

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
