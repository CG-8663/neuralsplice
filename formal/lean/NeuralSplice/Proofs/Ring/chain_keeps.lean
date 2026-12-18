import NeuralSplice.Specs.Ring
import NeuralSplice.Proofs.Ring.submit_layout

namespace NeuralSplice.Ring
variable {Tok State : Type}

-- A chained round. `prior` is everything before the last block, earlier blocks
-- included. A block is submitted only behind rows that all matched, so its own
-- first row is kept (managed_resolve refuses any other row count): the ring
-- covers the trim, again without history or replay.
theorem chain_keeps (prior : List Tok) {block : List Tok} {keep : Nat}
    (width : block.length ≤ 8) (first : 0 < keep) (kept : keep ≤ block.length) :
    (commit (submit prior block) (block.length - keep) false).map logical =
      some (prior ++ block.take keep) := by
  by_cases full : keep = block.length
  · subst full
    simp [commit, (submit_layout prior block).1]
  · have shape : submit prior block = ⟨prior, block, block.length - 1⟩ := by
      have rows : 1 < block.length ∧ block.length ≤ 8 := by omega
      simp [submit, rows]
    have some_trim : block.length - keep ≠ 0 := by omega
    have ring : block.length - keep < 8 ∧ block.length - keep ≤ block.length - 1 := by omega
    have len : block.length - (block.length - keep) = keep := by omega
    simp [shape, commit, some_trim, ring, logical, len]

end NeuralSplice.Ring
