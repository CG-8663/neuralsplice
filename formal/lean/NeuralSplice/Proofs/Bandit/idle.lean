import NeuralSplice.Specs.Bandit

namespace NeuralSplice.Bandit

theorem idle (a : Arm) (r : Nat) : observe a false r = a := rfl

end NeuralSplice.Bandit
