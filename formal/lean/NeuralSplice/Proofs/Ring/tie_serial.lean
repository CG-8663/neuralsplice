import NeuralSplice.Specs.Ring
import NeuralSplice.Proofs.Ring.retained_rows

namespace NeuralSplice.Ring
variable {Tok State : Type}

-- `batch` is the anchor followed by draft inputs. At j=0 replay the anchor;
-- otherwise the last matching draft is precisely batch[j].
theorem tie_serial (step : State → Tok → State) (init : State)
    {r : Cache Tok} {prior batch : List Tok} {j : Nat}
    (layout : logical r = prior ++ batch) (valid : r.budget ≤ r.pending.length)
    (fragile : j < batch.length) :
    ((commit r (trimCount batch.length j true) true).map logical).map
      (fun kept => step (kept.foldl step init) batch[j]) =
    some ((prior ++ batch.take (j+1)).foldl step init) := by
  rw [trimCount, ite_eq_left rfl, retained_rows layout valid (Nat.le_of_lt fragile),
      List.take_succ_eq_append_getElem fragile]
  simp only [Option.map_some, List.foldl_append, List.foldl_cons, List.foldl_nil]

end NeuralSplice.Ring
