import NeuralSplice.Rollback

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

-- llama-memory-recurrent.cpp (fb8774a7): rs_max and rs_pend describe
-- only the last physical ubatch, not the entire logical VERIFY.
def submit (prior rows : List Tok) : Cache Tok :=
  if 1 < rows.length ∧ rows.length ≤ 8 then ⟨prior, rows, rows.length - 1⟩
  else ⟨prior ++ rows, [], 0⟩

theorem submit_layout (prior rows : List Tok) :
    logical (submit prior rows) = prior ++ rows ∧
    (submit prior rows).budget ≤ (submit prior rows).pending.length := by
  unfold submit
  split <;> simp [logical]

-- If the last submit cannot cover the trim, imported prefixes cannot be
-- reconstructed. With complete history the worker instead replays from zero.
def commit (r : Cache Tok) (trim : Nat) (complete : Bool) : Option (Cache Tok) :=
  if trim = 0 then some r
  else if trim < 8 ∧ trim ≤ r.budget then
    some ⟨r.base, r.pending.take (r.pending.length - trim), 0⟩
  else if complete && trim ≤ (logical r).length then
    some ⟨(logical r).take ((logical r).length - trim), [], 0⟩
  else none

theorem single_use {r next : Cache Tok} {t : Nat} {complete : Bool}
    (positive : 0 < t) (ok : commit r t complete = some next) :
    next.budget = 0 := by
  unfold commit at ok
  split at ok
  · omega
  split at ok
  · cases ok; rfl
  split at ok
  · cases ok; rfl
  contradiction

theorem exact_trim (r : Cache Tok) (t : Nat)
    (valid : r.budget ≤ r.pending.length) (bound : t ≤ (logical r).length) :
    (commit r t true).map logical = some ((logical r).take ((logical r).length - t)) := by
  unfold commit
  split
  · rename_i zero; simp [zero]
  split
  · have len : (logical r).length - t = r.base.length + (r.pending.length - t) := by
      rw [logical, List.length_append]; omega
    rw [len, List.take_add]
    simp [logical]
  · simp [logical] at bound ⊢
    exact bound

-- In ls_bench.run_spec_pipeline the target retains one input per emitted
-- token. Ordinary acceptance emits m+1; at a guarded row j it emits only j.
def trimCount (width matched : Nat) (guarded : Bool) :=
  if guarded then width - matched else width - 1 - matched

theorem trim_balance {width matched : Nat} (row : matched < width) (guarded : Bool) :
    trimCount width matched guarded + (if guarded then matched else matched + 1) = width := by
  cases guarded <;> simp [trimCount] <;> omega

theorem retained_rows {r : Cache Tok} {prior batch : List Tok} {n : Nat}
    (layout : logical r = prior ++ batch) (valid : r.budget ≤ r.pending.length)
    (count : n ≤ batch.length) :
    (commit r (batch.length - n) true).map logical = some (prior ++ batch.take n) := by
  rw [exact_trim r _ valid (by rw [layout, List.length_append]; omega),
      layout, List.length_append]
  have len : prior.length + batch.length - (batch.length - n) = prior.length + n := by omega
  rw [len, List.take_add, List.take_left, List.drop_left]

-- `batch` is the anchor followed by draft inputs. At j=0 replay the anchor;
-- otherwise the last matching draft is precisely batch[j].
theorem tie_serial (step : State → Tok → State) (init : State)
    {r : Cache Tok} {prior batch : List Tok} {j : Nat}
    (layout : logical r = prior ++ batch) (valid : r.budget ≤ r.pending.length)
    (fragile : j < batch.length) :
    ((commit r (trimCount batch.length j true) true).map logical).map
      (fun kept => step (kept.foldl step init) batch[j]) =
    some ((prior ++ batch.take (j+1)).foldl step init) := by
  rw [trimCount, ite_eq_left rfl, retained_rows layout valid (Nat.le_of_lt fragile),
      List.take_succ_eq_append_getElem fragile]
  simp only [Option.map_some, List.foldl_append, List.foldl_cons, List.foldl_nil]

-- Connect the recurrent state after the scalar step to the actual reference
-- stream, using the accepted-token predicate rather than assuming the prefix.
theorem tie_lossless (step : State → Tok → State) (init : State)
    {r : Cache Tok} {prior draft ref : List Tok} {anchor : Tok} {j : Nat}
    (layout : logical r = prior ++ (anchor :: draft)) (valid : r.budget ≤ r.pending.length)
    (accepted : Rollback.Accepts ref (prior ++ [anchor]) draft j) :
    ((commit r (trimCount (draft.length + 1) j true) true).map logical).map
      (fun kept => step (kept.foldl step init)
        (getElem (anchor :: draft) j (by simpa using Nat.lt_succ_of_le accepted.2.1))) =
    some ((ref.take (prior.length + 1 + j)).foldl step init) := by
  have h := List.prefix_iff_eq_take.mp (Rollback.accepted_prefix accepted)
  rw [List.length_append, List.length_take, Nat.min_eq_left accepted.2.1,
      List.length_append, List.length_singleton] at h
  rw [← h]
  simpa using tie_serial step init (j := j) layout valid (by simpa using Nat.lt_succ_of_le accepted.2.1)

/- LSP1_MANAGED (ls_managed.h): the worker itself submits the anchor and at most
   seven proposals as one VERIFY, then trims the rejected rows. Proposals are
   capped at verify_limit - 1, so the round is one physical ubatch. With
   --draft-chain a wider draft goes in blocks of at most eight rows and the chain
   stops after the block that holds the first rejection (`chain_keeps`). -/

-- The ring covers every managed round without history or replay, and the cache
-- keeps the anchor plus the accepted proposals: the reply's last token is not
-- in it and becomes the next anchor.
theorem managed_keeps (prior : List Tok) (anchor : Tok) {draft : List Tok} {m : Nat}
    (width : draft.length ≤ 7) (accepted : m ≤ draft.length) :
    (commit (submit prior (anchor :: draft)) (draft.length - m) false).map logical =
      some (prior ++ anchor :: draft.take m) := by
  by_cases full : m = draft.length
  · subst full
    simp [commit, (submit_layout prior (anchor :: draft)).1]
  · have shape : submit prior (anchor :: draft) = ⟨prior, anchor :: draft, draft.length⟩ := by
      have rows : 0 < draft.length ∧ draft.length ≤ 7 := by omega
      simp [submit, rows]
    have some_trim : draft.length - m ≠ 0 := by omega
    have ring : draft.length - m < 8 ∧ draft.length - m ≤ draft.length := by omega
    have kept : draft.length + 1 - (draft.length - m) = m + 1 := by omega
    simp [shape, commit, some_trim, ring, logical, kept]

-- With the acceptance rule of Rollback, what a managed round leaves in the
-- cache is a prefix of the target's own greedy stream.
theorem managed_lossless {ref prior draft : List Tok} {anchor : Tok} {m : Nat}
    (width : draft.length ≤ 7)
    (accepted : Rollback.Accepts ref (prior ++ [anchor]) draft m) :
    ∃ kept, (commit (submit prior (anchor :: draft)) (draft.length - m) false).map logical
        = some kept ∧ kept <+: ref := by
  refine ⟨prior ++ anchor :: draft.take m, managed_keeps prior anchor width accepted.2.1, ?_⟩
  simpa using Rollback.accepted_prefix accepted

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

-- Seven proposals fill the eight-row ring in one block; the sixth rejected drops two rows.
example : (commit (submit [7,1,2,3] [4,5,6,7,8,9,10,11]) 2 false).map logical = some [7,1,2,3,4,5,6,7,8,9] := by decide
-- A one-row tail block is only submitted when its row matched: nothing to trim.
example : (commit (submit [7,1,2,3] [4]) 0 false).map logical = some [7,1,2,3,4] := by decide

-- Three proposals, the second rejected: the ring drops two rows, no replay.
example : (commit (submit [7] [1,2,3,4]) (3-1) false).map logical = some [7,1,2] := by decide
-- Why the cap: a ninth row leaves the ring, and even a one-row trim needs history.
example : (commit (submit [7] [1,2,3,4,5,6,7,8,9]) 1 false).map logical = none := by decide

-- Eight rows may discard seven via the ring, never all eight. A width-one
-- tail also forces replay even for a single-row trim.
example : (commit (submit [7] [1,2,3,4,5,6,7,8]) 7 false).map logical = some [7,1] := by decide
example : (commit (submit [7] [1,2,3,4,5,6,7,8]) 8 false).map logical = none := by decide
example : (commit (submit [7,1,2,3,4] [5]) 1 false).map logical = none := by decide

-- Old width-1-j trim, j=0: serial replay duplicates the anchor.
example : ((commit (submit [7] [1,2,3,4]) (4-1-0) true).map logical).map
    (fun kept => kept ++ [1]) ≠ some [7,1] := by decide

end NeuralSplice.Ring
