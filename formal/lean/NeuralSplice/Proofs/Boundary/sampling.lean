import NeuralSplice.Specs.Boundary
import NeuralSplice.Proofs.Boundary.balance

namespace NeuralSplice.Boundary

-- Probability at a single token, cross-multiplied by the residual
-- normalizer. The zero-normalizer branch must also be correct, not 0=0.
theorem sampling (rows : List Row) (r : Row) (present : r ∈ rows)
    (normalized : mass Prod.fst rows = mass Prod.snd rows) (allow : Bool) :
    let z := mass (residual allow) rows
    let rejected := mass Prod.snd rows - mass (accepted allow) rows
    (if z = 0 then accepted allow r = r.1 ∧ rejected = 0
     else accepted allow r * z + rejected * residual allow r = r.1 * z) := by
  have total := balance rows allow
  have eq : mass Prod.snd rows - mass (accepted allow) rows = mass (residual allow) rows := by omega
  dsimp only
  rw [eq]
  split
  · rename_i zero
    have le : residual allow r = 0 :=
      List.sum_eq_zero_iff_forall_eq_nat.mp zero _ (List.mem_map_of_mem present)
    exact ⟨by cases allow <;> simp [residual, accepted] at le ⊢ <;> omega, zero⟩
  · rw [Nat.mul_comm _ (residual allow r), ← Nat.add_mul]
    have recover : accepted allow r + residual allow r = r.1 := by
      cases allow <;> simp [accepted, residual] <;> omega
    rw [recover]

end NeuralSplice.Boundary
