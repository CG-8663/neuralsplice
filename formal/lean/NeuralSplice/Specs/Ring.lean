import NeuralSplice.Specs.Rollback

/- ls_worker_llamacpp.cpp: calibrated recurrent replay, n_rs_seq = 7 on the
   Qwen4 split ring (CUDA_VERIFY_ROWS = 8; the dense whole-model ring stays at
   n_rs_seq = 3, a special case of every bound below).
   Model one unshared sequence. `base` is materialized, `pending` is replayed
   before the next submit. A complete token history can rebuild either part.
   We prove input order for any deterministic recurrence, not kernel numerics. -/
namespace NeuralSplice.Ring

variable {Tok State : Type}

structure Cache (Tok : Type) where
  base : List Tok
  pending : List Tok
  budget : Nat

def logical (r : Cache Tok) := r.base ++ r.pending

def submit (prior rows : List Tok) : Cache Tok :=
  if 1 < rows.length ∧ rows.length ≤ 8 then ⟨prior, rows, rows.length - 1⟩
  else ⟨prior ++ rows, [], 0⟩

def commit (r : Cache Tok) (trim : Nat) (complete : Bool) : Option (Cache Tok) :=
  if trim = 0 then some r
  else if trim < 8 ∧ trim ≤ r.budget then
    some ⟨r.base, r.pending.take (r.pending.length - trim), 0⟩
  else if complete && trim ≤ (logical r).length then
    some ⟨(logical r).take ((logical r).length - trim), [], 0⟩
  else none

def trimCount (width matched : Nat) (guarded : Bool) :=
  if guarded then width - matched else width - 1 - matched


def Claims.submit_layout (prior rows : List Tok) : Prop :=
  logical (submit prior rows) = prior ++ rows ∧
    (submit prior rows).budget ≤ (submit prior rows).pending.length

def Claims.single_use {r next : Cache Tok} {t : Nat} {complete : Bool}
    (positive : 0 < t) (ok : commit r t complete = some next) : Prop :=
  next.budget = 0

def Claims.exact_trim (r : Cache Tok) (t : Nat)
    (valid : r.budget ≤ r.pending.length) (bound : t ≤ (logical r).length) : Prop :=
  (commit r t true).map logical = some ((logical r).take ((logical r).length - t))

def Claims.trim_balance {width matched : Nat} (row : matched < width) (guarded : Bool) : Prop :=
  trimCount width matched guarded + (if guarded then matched else matched + 1) = width

def Claims.retained_rows {r : Cache Tok} {prior batch : List Tok} {n : Nat}
    (layout : logical r = prior ++ batch) (valid : r.budget ≤ r.pending.length)
    (count : n ≤ batch.length) : Prop :=
  (commit r (batch.length - n) true).map logical = some (prior ++ batch.take n)

def Claims.tie_serial (step : State → Tok → State) (init : State)
    {r : Cache Tok} {prior batch : List Tok} {j : Nat}
    (layout : logical r = prior ++ batch) (valid : r.budget ≤ r.pending.length)
    (fragile : j < batch.length) : Prop :=
  ((commit r (trimCount batch.length j true) true).map logical).map
      (fun kept => step (kept.foldl step init) batch[j]) =
    some ((prior ++ batch.take (j+1)).foldl step init)

def Claims.tie_lossless (step : State → Tok → State) (init : State)
    {r : Cache Tok} {prior draft ref : List Tok} {anchor : Tok} {j : Nat}
    (layout : logical r = prior ++ (anchor :: draft)) (valid : r.budget ≤ r.pending.length)
    (accepted : Rollback.Accepts ref (prior ++ [anchor]) draft j) : Prop :=
  ((commit r (trimCount (draft.length + 1) j true) true).map logical).map
      (fun kept => step (kept.foldl step init)
        (getElem (anchor :: draft) j (Nat.lt_succ_of_le accepted.2.1))) =
    some ((ref.take (prior.length + 1 + j)).foldl step init)

def Claims.managed_keeps (prior : List Tok) (anchor : Tok) {draft : List Tok} {m : Nat}
    (width : draft.length ≤ 7) (accepted : m ≤ draft.length) : Prop :=
  (commit (submit prior (anchor :: draft)) (draft.length - m) false).map logical =
    some (prior ++ anchor :: draft.take m)

def Claims.managed_lossless {ref prior draft : List Tok} {anchor : Tok} {m : Nat}
    (width : draft.length ≤ 7)
    (accepted : Rollback.Accepts ref (prior ++ [anchor]) draft m) : Prop :=
  ∃ kept, (commit (submit prior (anchor :: draft)) (draft.length - m) false).map logical
      = some kept ∧ kept <+: ref

def Claims.chain_keeps (prior : List Tok) {block : List Tok} {keep : Nat}
    (width : block.length ≤ 8) (first : 0 < keep) (kept : keep ≤ block.length) : Prop :=
  (commit (submit prior block) (block.length - keep) false).map logical =
    some (prior ++ block.take keep)


end NeuralSplice.Ring
