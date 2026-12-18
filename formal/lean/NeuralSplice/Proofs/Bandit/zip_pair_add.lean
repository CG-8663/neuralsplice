import NeuralSplice.Specs.Bandit

namespace NeuralSplice.Wht

/-- Pointwise: (a+b)+(a-b) = 2a (needs equal lengths). -/
theorem zip_pair_add {a b : List Int} (hlen : a.length = b.length) :
    (a.zipWith (· + ·) b).zipWith (· + ·) (a.zipWith (· - ·) b)
      = a.map (2 * ·) := by
  apply List.ext_getElem?; intro i
  simp only [List.getElem?_zipWith, List.getElem?_map]
  cases ha : a[i]? with
  | none => simp
  | some x =>
    have hai : i < a.length := by
      have h0 : ¬(a.length ≤ i) := fun hle => by
        rw [List.getElem?_eq_none hle] at ha; simp at ha
      omega
    have hbi : i < b.length := hlen ▸ hai
    rw [List.getElem?_eq_getElem hbi]
    simp; omega

end NeuralSplice.Wht
