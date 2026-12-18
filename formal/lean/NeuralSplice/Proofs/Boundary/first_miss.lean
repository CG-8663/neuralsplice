import NeuralSplice.Specs.Boundary

namespace NeuralSplice.Boundary

theorem first_miss (draft target : List Nat) :
    let m := matchLen draft target
    m ≤ draft.length ∧ m ≤ target.length ∧ draft.take m = target.take m := by
  induction draft generalizing target with
  | nil => simp [matchLen]
  | cons d ds ih =>
    cases target with
    | nil => simp [matchLen]
    | cons t ts =>
      by_cases h : d = t
      · subst d
        simpa [matchLen, Nat.add_comm 1] using ih ts
      · simp [matchLen, h]

end NeuralSplice.Boundary
