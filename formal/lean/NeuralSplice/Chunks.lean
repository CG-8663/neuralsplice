/- xkv/wire.py: one encoded K or V plane of one head. The same sorted
   spans apply independently to every plane, with its own byte stride.
   Assumes intact payload bytes and matching cached prefix/scale; not a
   claim that quantization or a checksum is injective. -/
namespace NeuralSplice.Chunks

abbrev Span := Nat × Nat

-- _check_tiling after sorting, starting at the verified prefix length.
def tiles (stop : Nat) : Nat → List Span → Bool
  | atToken, [] => atToken == stop
  | atToken, (a, t) :: rest => a == atToken && t != 0 && tiles stop (a + t) rest

def unpack (src : List UInt8) (stride : Nat) : List Span → List UInt8
  | [] => []
  | (a, t) :: rest => (src.drop (a * stride)).take (t * stride) ++ unpack src stride rest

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

-- A gap and overlap can cancel in the byte count; neither passes tiling.
example : tiles 6 2 [(2,2), (3,2)] = false := by decide
example : tiles 6 2 [(2,3), (5,1)] = true := by decide

end NeuralSplice.Chunks
