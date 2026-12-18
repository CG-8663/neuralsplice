import NeuralSplice.Specs.Bandit

namespace NeuralSplice.Wht

/-- Pointwise: (x1-y1)+(x2-y2) = (x1+x2)-(y1+y2). -/
theorem zip_mp (x1 y1 x2 y2 : List Int) :
    (x1.zipWith (· - ·) y1).zipWith (· + ·) (x2.zipWith (· - ·) y2)
      = (x1.zipWith (· + ·) x2).zipWith (· - ·) (y1.zipWith (· + ·) y2) := by
  apply List.ext_getElem?; intro i
  simp only [List.getElem?_zipWith]
  cases x1[i]? <;> cases y1[i]? <;> cases x2[i]? <;> cases y2[i]? <;>
    simp_all <;> omega

end NeuralSplice.Wht
