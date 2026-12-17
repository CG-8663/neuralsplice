import NeuralSplice.Ring

/- Neural Conductor and Neural Reflex may cap the offer, not choose a
   replacement token. All probabilities below are conditional on the real
   committed history. No claim about floating-point rounding or RNG streams. -/
namespace NeuralSplice.Boundary

-- The first miss ends the round even if a later row would match.
def matchLen : List Nat → List Nat → Nat
  | d :: ds, t :: ts => if d == t then 1 + matchLen ds ts else 0
  | _, _ => 0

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

-- Common-denominator probability masses (target p, draft q) per token.
-- Acceptance q * min(1,p/q) is min(p,q), including zero draft support.
-- Resample proportionally to (p-q)+. A forced stop instead samples p.
abbrev Row := Nat × Nat

def mass (f : Row → Nat) (rows : List Row) := (rows.map f).sum
def accepted (allow : Bool) (r : Row) := if allow then min r.1 r.2 else 0
def residual (allow : Bool) (r : Row) := if allow then r.1 - r.2 else r.1

theorem balance (rows : List Row) (allow : Bool) :
    mass Prod.fst rows = mass (accepted allow) rows + mass (residual allow) rows := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
    cases allow <;> simp [mass, accepted, residual] at * <;> omega

-- Probability at a single token, cross-multiplied by the residual
-- normalizer. The zero-normalizer branch must also be correct, not 0=0.
theorem sampling (rows : List Row) (r : Row) (present : r ∈ rows)
    (normalized : mass Prod.fst rows = mass Prod.snd rows) (allow : Bool) :
    let z := mass (residual allow) rows
    let rejected := mass Prod.snd rows - mass (accepted allow) rows
    (if z = 0 then accepted allow r = r.1 ∧ rejected = 0
     else accepted allow r * z + rejected * residual allow r = r.1 * z) := by
  have total := balance rows allow
  have eq : mass Prod.snd rows - mass (accepted allow) rows = mass (residual allow) rows := by omega
  dsimp only
  rw [eq]
  split
  · rename_i zero
    have le : residual allow r = 0 :=
      List.sum_eq_zero_iff_forall_eq_nat.mp zero _ (List.mem_map_of_mem present)
    exact ⟨by cases allow <;> simp [residual, accepted] at le ⊢ <;> omega, zero⟩
  · rw [Nat.mul_comm _ (residual allow r), ← Nat.add_mul]
    have recover : accepted allow r + residual allow r = r.1 := by
      cases allow <;> simp [accepted, residual] <;> omega
    rw [recover]

end NeuralSplice.Boundary
