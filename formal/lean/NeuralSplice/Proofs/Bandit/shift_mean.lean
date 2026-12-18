import NeuralSplice.Specs.Bandit

namespace NeuralSplice.Bandit

theorem shift_mean (a : Arm) : (shift a).reward * a.mass = a.reward * (shift a).mass := rfl

end NeuralSplice.Bandit
