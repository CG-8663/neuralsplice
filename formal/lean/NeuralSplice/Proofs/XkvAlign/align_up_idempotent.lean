import NeuralSplice.Specs.XkvAlign

namespace NeuralSplice.XkvAlign

theorem align_up_idempotent (v a : Nat) (ha : 0 < a) (h : v % a = 0) :
    alignUp v a = v ∧ alignUp v a % a = 0 := by
  have hv : a * (v / a) = v := by
    have hsum := Nat.div_add_mod v a
    rw [h, Nat.add_zero] at hsum
    exact hsum
  unfold alignUp
  have hdiv : (v + (a - 1)) / a = v / a := by
    calc
      (v + (a - 1)) / a = (a * (v / a) + (a - 1)) / a := by
        conv =>
          lhs
          arg 1
          arg 1
          rw [← hv]
      _ = ((a - 1) + a * (v / a)) / a := by rw [Nat.add_comm]
      _ = (a - 1) / a + v / a := Nat.add_mul_div_left (a - 1) (v / a) ha
      _ = v / a := by
        rw [Nat.div_eq_of_lt (show a - 1 < a by omega)]
        omega
  refine ⟨?_, ?_⟩
  · rw [hdiv, Nat.mul_comm]
    exact hv
  · rw [hdiv]
    exact Nat.mod_eq_zero_of_dvd (Nat.dvd_mul_left a (v / a))

end NeuralSplice.XkvAlign
