import NeuralSplice.Specs.Chunks

namespace NeuralSplice.Chunks

theorem exact_plane {src cached : List UInt8} {stride stop offset : Nat} {spans : List Span}
    (size : src.length = stop * stride) (hit : cached = src.take (offset * stride))
    (ok : tiles stop offset spans) : cached ++ unpack src stride spans = src := by
  subst cached
  induction spans generalizing offset with
  | nil =>
    simp [tiles] at ok
    simp [unpack, ok, ← size]
  | cons s rest ih =>
    obtain ⟨a,t⟩ := s
    simp only [tiles, Bool.and_eq_true, beq_iff_eq] at ok
    obtain ⟨⟨rfl, _⟩, next⟩ := ok
    rw [unpack, ← List.append_assoc, ← List.take_add, ← Nat.add_mul]
    exact ih next

end NeuralSplice.Chunks
