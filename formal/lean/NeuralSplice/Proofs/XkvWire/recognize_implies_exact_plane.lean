import NeuralSplice.Specs.XkvWire
import NeuralSplice.Proofs.XkvWire.recognize_sound
import NeuralSplice.Proofs.Chunks.exact_plane

namespace NeuralSplice.XkvWire

theorem recognize_implies_exact_plane {cfg : StreamConfig} {raw : List UInt8}
    {vs : ValidStream} {src cached : List UInt8} {stride layer which : Nat}
    (ok : recognize cfg raw = .ok vs)
    (hLayer : layer < cfg.nLayer) (hWhich : which < 2)
    (size : src.length = cfg.nTokens * stride)
    (hit : cached = src.take (cfg.wireStart * stride)) :
    cached ++ Chunks.unpack src stride (sortSpans (spansFor layer which vs.chunkSpans)) = src := by
  have ⟨_, _, htile, _⟩ := recognize_sound ok
  unfold allPlanesTile at htile
  rw [List.all_eq_true] at htile
  have hmem : layer ∈ List.range cfg.nLayer := List.mem_range.mpr hLayer
  have hpair := htile layer hmem
  simp only [Bool.and_eq_true] at hpair
  have hwhichTile :
      Chunks.tiles cfg.nTokens cfg.wireStart (sortSpans (spansFor layer which vs.chunkSpans)) = true := by
    match which, hWhich with
    | 0, _ => exact hpair.1
    | 1, _ => exact hpair.2
  exact Chunks.exact_plane size hit hwhichTile

end NeuralSplice.XkvWire
