import NeuralSplice.Specs.Ring

namespace NeuralSplice.Ring
variable {Tok State : Type}

theorem trim_balance {width matched : Nat} (row : matched < width) (guarded : Bool) :
    trimCount width matched guarded + (if guarded then matched else matched + 1) = width := by
  cases guarded <;> simp [trimCount] <;> omega

end NeuralSplice.Ring
