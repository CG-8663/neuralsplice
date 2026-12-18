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


def Claims.exact_plane {src cached : List UInt8} {stride stop offset : Nat} {spans : List Span}
    (size : src.length = stop * stride) (hit : cached = src.take (offset * stride))
    (ok : tiles stop offset spans) : Prop :=
  cached ++ unpack src stride spans = src


end NeuralSplice.Chunks
