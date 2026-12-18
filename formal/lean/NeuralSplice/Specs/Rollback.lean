/- Spec-fabric SF1: lossless speculative rollback, arbitrary length. -/
namespace NeuralSplice.Rollback

variable {Tok : Type}

/-- `ref` is the target's greedy stream. Compare each proposed token at
    its absolute target position, never accepting past either end. -/
def Accepts (ref vctx p : List Tok) (n : Nat) : Prop :=
  vctx <+: ref ∧ n ≤ p.length ∧ vctx.length + n ≤ ref.length ∧
    ∀ i, i < n → p[i]? = ref[vctx.length + i]?

/-- One verify+apply step: append the accepted prefix and the target's
bonus token — the element of `ref` right after the accepted region
(empty at end-of-sequence). -/
def stepCommit (ref vctx p : List Tok) (n : Nat) : List Tok :=
  vctx ++ p.take n ++ (ref.drop (vctx.length + n)).take 1

/-- A whole session is a fold of accepted steps. -/
def run (ref : List Tok) (steps : List (List Tok × Nat)) : List Tok :=
  steps.foldl (fun ctx ⟨p, n⟩ => stepCommit ref ctx p n) []

/-- Check each verdict at the actual context reached, not at every possible
    prefix (which would rule out positive acceptance at end of stream). -/
def Valid (ref ctx : List Tok) : List (List Tok × Nat) → Prop
  | [] => True
  | (p, n) :: rest => Accepts ref ctx p n ∧ Valid ref (stepCommit ref ctx p n) rest

/-- Draft-side rollback after a verdict: the cache is truncated to the
committed tokens. -/
def draftApply (dctx p : List Tok) (n : Nat) (bonus : Tok) : List Tok × List Tok :=
  (dctx ++ p.take n ++ [bonus], (dctx ++ p).take (dctx.length + n))

/-- A retransmitted step is answered from the verdict cache and never
re-applied (the `DedupBug = false` branch of the TLA `Verify` action):
`seen` is the dedup set of already-applied step ids. -/
def verifyDedup (seen : List Nat) (s : α) (f : α → α) (stepId : Nat) : α :=
  if stepId ∈ seen then s else f s

def Claims.accepted_prefix {ref vctx p : List Tok} {n : Nat}
    (h : Accepts ref vctx p n) : Prop :=
  vctx ++ p.take n <+: ref

def Claims.stepCommit_shape {ref vctx p : List Tok} {n : Nat}
    (h : Accepts ref vctx p n) : Prop :=
  stepCommit ref vctx p n = ref.take (vctx.length + n + 1)

def Claims.stepCommit_prefix {ref vctx p : List Tok} {n : Nat}
    (h : Accepts ref vctx p n) : Prop :=
  stepCommit ref vctx p n <+: ref

def Claims.stepCommit_progress {ref vctx p : List Tok} {n : Nat}
    (h : Accepts ref vctx p n) (hroom : vctx.length + n + 1 ≤ ref.length) : Prop :=
  (stepCommit ref vctx p n).length = vctx.length + n + 1

def Claims.run_lossless {ref : List Tok} (steps : List (List Tok × Nat))
    (init : List Tok) (hinit : init <+: ref) (hacc : Valid ref init steps) : Prop :=
  steps.foldl (fun ctx ⟨p, n⟩ => stepCommit ref ctx p n) init <+: ref

def Claims.run_equiv_greedy {ref : List Tok} (steps : List (List Tok × Nat))
    (hacc : Valid ref [] steps) (hlen : (run ref steps).length = ref.length) : Prop :=
  run ref steps = ref

def Claims.draftApply_cache_committed (dctx p : List Tok) (n : Nat) (bonus : Tok) : Prop :=
  (draftApply dctx p n bonus).2 <+: (draftApply dctx p n bonus).1

def Claims.dedup_no_reapply {seen : List Nat} {s : α} {f : α → α} {stepId : Nat}
    (h : stepId ∈ seen) : Prop :=
  verifyDedup seen s f stepId = s

def Claims.dedup_idempotent (seen : List Nat) (s : α) (f : α → α) (stepId : Nat) : Prop :=
  verifyDedup (stepId :: seen) (verifyDedup seen s f stepId) f stepId
    = verifyDedup seen s f stepId

end NeuralSplice.Rollback
