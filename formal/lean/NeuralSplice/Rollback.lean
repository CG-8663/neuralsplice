/- Spec-fabric SF1: lossless speculative rollback, arbitrary length.

Model of formal/SpecFabricRollback.tla: the verify side commits
`vctx ++ p.take n ++ bonus`, where `bonus` is the target's next greedy
token (the element of `ref` right after the accepted region). The
acceptance rule only admits proposed tokens equal to the target's own
greedy continuation, so `vctx ++ p.take n` stays a prefix of `ref`.
The draft side rolls its cache back to `dctx ++ p.take n` — no cache
ever keeps an uncommitted token. -/

namespace NeuralSplice.Rollback

variable {Tok : Type}

/-- `ref` is the target's greedy stream. Compare each proposed token at
    its absolute target position, never accepting past either end. -/
def Accepts (ref vctx p : List Tok) (n : Nat) : Prop :=
  vctx <+: ref ∧ n ≤ p.length ∧ vctx.length + n ≤ ref.length ∧
    ∀ i, i < n → p[i]? = ref[vctx.length + i]?

theorem accepted_prefix {ref vctx p : List Tok} {n : Nat}
    (h : Accepts ref vctx p n) : vctx ++ p.take n <+: ref := by
  obtain ⟨prior, hp, hr, matchesAt⟩ := h
  have eq : p.take n = (ref.drop vctx.length).take n := by
    apply List.ext_getElem
    · simp only [List.length_take, List.length_drop]
      omega
    · intro i hi hj
      have bound : i < n := by simp only [List.length_take] at hi; omega
      have token := matchesAt i bound
      rw [List.getElem?_eq_getElem (by omega), List.getElem?_eq_getElem (by omega)] at token
      rw [List.getElem_take, List.getElem_take, List.getElem_drop]
      exact Option.some.inj token
  rw [eq, List.prefix_iff_eq_take, List.length_append, List.take_add,
      ← List.prefix_iff_eq_take.mp prior]
  simp

/-- One verify+apply step: append the accepted prefix and the target's
bonus token — the element of `ref` right after the accepted region
(empty at end-of-sequence). -/
def stepCommit (ref vctx p : List Tok) (n : Nat) : List Tok :=
  vctx ++ p.take n ++ (ref.drop (vctx.length + n)).take 1

theorem stepCommit_shape {ref vctx p : List Tok} {n : Nat}
    (h : Accepts ref vctx p n) :
    stepCommit ref vctx p n = ref.take (vctx.length + n + 1) := by
  have hle := h.2.1
  obtain ⟨s, hs⟩ := accepted_prefix h
  have hlen : (vctx ++ p.take n).length = vctx.length + n := by
    rw [List.length_append, List.length_take, Nat.min_eq_left hle]
  simp only [stepCommit]
  rw [← hs, ← hlen, List.drop_left, List.take_add, List.take_left, List.drop_left]

/-- Lossless: a verify+apply step keeps the committed output a prefix
of the target's greedy output. -/
theorem stepCommit_prefix {ref vctx p : List Tok} {n : Nat}
    (h : Accepts ref vctx p n) : stepCommit ref vctx p n <+: ref := by
  rw [stepCommit_shape h]
  exact List.take_prefix _ _

/-- Progress: every accepted step grows the committed output whenever
the bonus token exists. -/
theorem stepCommit_progress {ref vctx p : List Tok} {n : Nat}
    (h : Accepts ref vctx p n) (hroom : vctx.length + n + 1 ≤ ref.length) :
    (stepCommit ref vctx p n).length = vctx.length + n + 1 := by
  rw [stepCommit_shape h, List.length_take]
  exact Nat.min_eq_left hroom

/-- A whole session is a fold of accepted steps. -/
def run (ref : List Tok) (steps : List (List Tok × Nat)) : List Tok :=
  steps.foldl (fun ctx ⟨p, n⟩ => stepCommit ref ctx p n) []

/-- Check each verdict at the actual context reached, not at every possible
    prefix (which would rule out positive acceptance at end of stream). -/
def Valid (ref ctx : List Tok) : List (List Tok × Nat) → Prop
  | [] => True
  | (p, n) :: rest => Accepts ref ctx p n ∧ Valid ref (stepCommit ref ctx p n) rest

theorem run_lossless {ref : List Tok} (steps : List (List Tok × Nat))
    (init : List Tok) (hinit : init <+: ref) (hacc : Valid ref init steps) :
    steps.foldl (fun ctx ⟨p, n⟩ => stepCommit ref ctx p n) init <+: ref := by
  induction steps generalizing init with
  | nil => exact hinit
  | cons st rest ih =>
    obtain ⟨p, n⟩ := st
    exact ih _ (stepCommit_prefix hacc.1) hacc.2

-- A positive acceptance followed by rejection at a different context.
example : Valid [1, 2, 3] [] [([1, 9], 1), ([9], 0)] := by
  simp [Valid, Accepts, stepCommit, List.prefix_iff_eq_take]

theorem run_equiv_greedy {ref : List Tok} (steps : List (List Tok × Nat))
    (hacc : Valid ref [] steps) (hlen : (run ref steps).length = ref.length) :
    run ref steps = ref :=
  (run_lossless steps [] List.nil_prefix hacc).eq_of_length hlen

/-- Draft-side rollback after a verdict: the cache is truncated to the
committed tokens. -/
def draftApply (dctx p : List Tok) (n : Nat) (bonus : Tok) : List Tok × List Tok :=
  (dctx ++ p.take n ++ [bonus], (dctx ++ p).take (dctx.length + n))

/-- Rollback keeps no uncommitted token: the post-verdict cache is a
prefix of the post-verdict context. -/
theorem draftApply_cache_committed (dctx p : List Tok) (n : Nat) (bonus : Tok) :
    (draftApply dctx p n bonus).2 <+: (draftApply dctx p n bonus).1 := by
  show (dctx ++ p).take (dctx.length + n) <+: dctx ++ p.take n ++ [bonus]
  rw [List.take_add, List.take_left, List.drop_left]
  exact ⟨[bonus], by simp [List.append_assoc]⟩

/-- A retransmitted step is answered from the verdict cache and never
re-applied (the `DedupBug = false` branch of the TLA `Verify` action):
`seen` is the dedup set of already-applied step ids. -/
def verifyDedup (seen : List Nat) (s : α) (f : α → α) (stepId : Nat) : α :=
  if stepId ∈ seen then s else f s

theorem dedup_no_reapply {seen : List Nat} {s : α} {f : α → α} {stepId : Nat}
    (h : stepId ∈ seen) : verifyDedup seen s f stepId = s := by
  simp [verifyDedup, h]

/-- Dedup is idempotent: once the step id is recorded in `seen`, the
same step can be replayed any number of times without re-applying. -/
theorem dedup_idempotent (seen : List Nat) (s : α) (f : α → α) (stepId : Nat) :
    verifyDedup (stepId :: seen) (verifyDedup seen s f stepId) f stepId
      = verifyDedup seen s f stepId := by
  unfold verifyDedup
  by_cases h : stepId ∈ seen <;> simp [h]

end NeuralSplice.Rollback
