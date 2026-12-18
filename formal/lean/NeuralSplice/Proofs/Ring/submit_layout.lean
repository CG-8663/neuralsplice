import NeuralSplice.Specs.Ring

namespace NeuralSplice.Ring
variable {Tok State : Type}

theorem submit_layout (prior rows : List Tok) :
    logical (submit prior rows) = prior ++ rows ∧
    (submit prior rows).budget ≤ (submit prior rows).pending.length := by
  unfold submit
  split <;> simp [logical]

end NeuralSplice.Ring
