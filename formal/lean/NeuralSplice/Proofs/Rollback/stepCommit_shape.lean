import NeuralSplice.Specs.Rollback
import NeuralSplice.Proofs.Rollback.accepted_prefix

namespace NeuralSplice.Rollback

theorem stepCommit_shape {ref vctx p : List Tok} {n : Nat}
    (h : Accepts ref vctx p n) :
    stepCommit ref vctx p n = ref.take (vctx.length + n + 1) := by
  have hle := h.2.1
  obtain ⟨s, hs⟩ := accepted_prefix h
  have hlen : (vctx ++ p.take n).length = vctx.length + n := by
    rw [List.length_append, List.length_take, Nat.min_eq_left hle]
  simp only [stepCommit]
  rw [← hs, ← hlen, List.drop_left, List.take_add, List.take_left, List.drop_left]

end NeuralSplice.Rollback
