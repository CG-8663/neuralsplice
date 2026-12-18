import NeuralSplice.Specs.Ring

/- Neural Conductor and Neural Reflex may cap the offer, not choose a
   replacement token. All probabilities below are conditional on the real
   committed history. No claim about floating-point rounding or RNG streams. -/
namespace NeuralSplice.Boundary

def matchLen : List Nat → List Nat → Nat
  | d :: ds, t :: ts => if d == t then 1 + matchLen ds ts else 0
  | _, _ => 0

abbrev Row := Nat × Nat

def mass (f : Row → Nat) (rows : List Row) := (rows.map f).sum
def accepted (allow : Bool) (r : Row) := if allow then min r.1 r.2 else 0
def residual (allow : Bool) (r : Row) := if allow then r.1 - r.2 else r.1


def Claims.first_miss (draft target : List Nat) : Prop :=
  let m := matchLen draft target
  m ≤ draft.length ∧ m ≤ target.length ∧ draft.take m = target.take m

def Claims.managed_serial {State : Type} (step : State → Nat → State) (init : State)
    (prior draft target : List Nat) (anchor cap : Nat) (width : cap ≤ 7)
    (room : matchLen (draft.take cap) target < target.length) : Prop :=
  let offer := draft.take cap
  let m := matchLen offer target
  let resolved := Ring.commit (Ring.submit prior (anchor :: offer)) (offer.length - m) false
  resolved.map (fun r => step ((Ring.logical r).foldl step init) target[m]) =
    some ((prior ++ anchor :: target.take (m + 1)).foldl step init)

def Claims.balance (rows : List Row) (allow : Bool) : Prop :=
  mass Prod.fst rows = mass (accepted allow) rows + mass (residual allow) rows

def Claims.sampling (rows : List Row) (r : Row) (present : r ∈ rows)
    (normalized : mass Prod.fst rows = mass Prod.snd rows) (allow : Bool) : Prop :=
  let z := mass (residual allow) rows
  let rejected := mass Prod.snd rows - mass (accepted allow) rows
  (if z = 0 then accepted allow r = r.1 ∧ rejected = 0
   else accepted allow r * z + rejected * residual allow r = r.1 * z)


end NeuralSplice.Boundary
