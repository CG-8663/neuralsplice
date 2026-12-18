import NeuralSplice.Specs.Ring

namespace NeuralSplice.Ring
variable {Tok State : Type}

theorem single_use {r next : Cache Tok} {t : Nat} {complete : Bool}
    (positive : 0 < t) (ok : commit r t complete = some next) :
    next.budget = 0 := by
  unfold commit at ok
  split at ok
  · omega
  split at ok
  · cases ok; rfl
  split at ok
  · cases ok; rfl
  contradiction

end NeuralSplice.Ring
