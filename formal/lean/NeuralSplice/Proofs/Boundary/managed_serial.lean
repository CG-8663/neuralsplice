import NeuralSplice.Specs.Boundary
import NeuralSplice.Proofs.Boundary.first_miss
import NeuralSplice.Proofs.Ring.managed_keeps

namespace NeuralSplice.Boundary

-- Three snapshots retain four rows including the anchor. The same
-- argument covers the widened split ring (seven snapshots). A supplied
-- target bonus is the first unaccepted position, never a rejected draft.
theorem managed_serial {State : Type} (step : State → Nat → State) (init : State)
    (prior draft target : List Nat) (anchor cap : Nat) (width : cap ≤ 7)
    (room : matchLen (draft.take cap) target < target.length) :
    let offer := draft.take cap
    let m := matchLen offer target
    let resolved := Ring.commit (Ring.submit prior (anchor :: offer)) (offer.length - m) false
    resolved.map (fun r => step ((Ring.logical r).foldl step init) target[m]) =
      some ((prior ++ anchor :: target.take (m + 1)).foldl step init) := by
  let offer := draft.take cap
  obtain ⟨bound, _, common⟩ := first_miss offer target
  have fit : offer.length ≤ 7 := by simp [offer]; omega
  have kept := Ring.managed_keeps prior anchor fit bound
  have bonus := List.take_succ_eq_append_getElem room
  have mapped := congrArg (Option.map (fun xs => step (List.foldl step init xs)
    (getElem target (matchLen offer target) room))) kept
  dsimp only
  rw [bonus, ← common]
  simpa [Option.map_map, Function.comp_def, List.foldl_append, offer] using mapped

end NeuralSplice.Boundary
