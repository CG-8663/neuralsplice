/- Single writer, ordered loads/stores, no counter wrap during one read.
   This models the sequence protocol, not hardware memory barriers. `val`
   represents an advisory field; the same interval argument applies to each
   field, regardless of when it is loaded between the sequence samples. -/
namespace NeuralSplice.Seqlock

structure Cell (D : Type) where
  seq : Nat
  issued : Nat
  expires : Nat
  val : D

variable {D : Type} {a b : Cell D}

/-- Publish in three stages. A body store may expose any mixture of fields. -/
inductive Store : Cell D → Cell D → Prop where
  | start (x : Cell D) (even : x.seq % 2 = 0) : Store x { x with seq := x.seq + 1 }
  | body (x : Cell D) (odd : x.seq % 2 = 1) (i e : Nat) (v : D) :
      Store x ⟨x.seq, i, e, v⟩
  | publish (x : Cell D) (odd : x.seq % 2 = 1) : Store x { x with seq := x.seq + 1 }

/-- Arbitrarily many writer stores between two reader loads, including zero. -/
inductive Between : Cell D → Cell D → Prop where
  | idle (x) : Between x x
  | step {x y z} : Store x y → Between y z → Between x z

theorem Between.mono (h : Between a b) : a.seq ≤ b.seq := by
  induction h with
  | idle => exact Nat.le_refl _
  | step s _ ih => cases s <;> simp at ih <;> omega

theorem stable_interval (h : Between a b) (even : a.seq % 2 = 0)
    (same : a.seq = b.seq) : a = b := by
  cases h with
  | idle => rfl
  | step s rest =>
    have bound := rest.mono
    cases s <;> simp at bound <;> omega

/-- Reader schedule: sequence, issued step, expiry, payload, sequence. -/
structure Trace (D : Type) where
  first : Cell D
  i : Cell D
  e : Cell D
  v : Cell D
  last : Cell D
  hi : Between first i
  he : Between i e
  hv : Between e v
  hl : Between v last

variable {t : Trace D} {epoch now : Nat}

theorem no_tear (even : t.first.seq % 2 = 0) (same : t.first.seq = t.last.seq) :
    t.first = t.i ∧ t.first = t.e ∧ t.first = t.v ∧ t.first = t.last := by
  have h₁ := t.hi.mono
  have h₂ := t.he.mono
  have h₃ := t.hv.mono
  have h₄ := t.hl.mono
  have i := stable_interval t.hi even (by omega)
  have e := stable_interval t.he (by omega) (by omega)
  have v := stable_interval t.hv (by omega) (by omega)
  have l := stable_interval t.hl (by omega) (by omega)
  exact ⟨i, i.trans e, i.trans (e.trans v), i.trans (e.trans (v.trans l))⟩

/-- Only sampled fields enter the decision. The second result counts reader
    loads in this projection, not elapsed time or writer progress. -/
def poll (t : Trace D) (epoch now : Nat) : Option D × Nat :=
  if t.first.seq = 0 ∨ t.first.seq % 2 = 1 then (none, 1)
  else if t.first.seq ≠ t.last.seq ∨ t.i.issued < epoch ∨ now < t.i.issued ∨ t.e.expires < now
       then (none, 5) else (some t.v.val, 5)

theorem read_linearizes {value : D} (ok : (poll t epoch now).1 = some value) :
    value = t.first.val ∧ t.first.seq ≠ 0 ∧ t.first.seq % 2 = 0 ∧
    epoch ≤ t.first.issued ∧ t.first.issued ≤ now ∧ now ≤ t.first.expires := by
  unfold poll at ok
  split at ok
  · contradiction
  rename_i ready
  split at ok
  · contradiction
  rename_i fresh
  obtain ⟨i, e, v, _⟩ := no_tear (t := t) (by omega) (by omega)
  simp only [← i, ← e] at fresh
  simp only [← v, Option.some.injEq] at ok
  exact ⟨ok.symm, by omega, by omega, by omega, by omega, by omega⟩

/-- Even a stalled writer or a race returns the caller's local policy within
    five reader loads; there is no retry precondition on the writer. -/
theorem fallback_bound (localPolicy : D)
    (bad : t.first.seq = 0 ∨ t.first.seq % 2 = 1 ∨ t.first.seq ≠ t.last.seq ∨
      t.i.issued < epoch ∨ now < t.i.issued ∨ t.e.expires < now) :
    (poll t epoch now).1 = none ∧ (poll t epoch now).1.getD localPolicy = localPolicy ∧
    (poll t epoch now).2 ≤ 5 := by
  unfold poll
  split
  · simp
  split
  · simp
  · omega

/-- Non-vacuity: an initialized, fresh, stable publication is delivered. -/
theorem deliver (ready : t.first.seq ≠ 0) (even : t.first.seq % 2 = 0)
    (same : t.first.seq = t.last.seq) (current : epoch ≤ t.first.issued)
    (started : t.first.issued ≤ now) (alive : now ≤ t.first.expires) :
    (poll t epoch now).1 = some t.first.val := by
  obtain ⟨i, e, v, _⟩ := no_tear even same
  unfold poll
  simp only [← i, ← e, ← v]
  split
  · omega
  split
  · omega
  · rfl

-- The reader can really mix an old issue step and a new expiry/payload.
-- Both timestamps would pass the freshness check; the changed counter rejects it.
example : ∃ r : Trace Nat, r.i.issued = 1 ∧ r.e.expires = 9 ∧ r.v.val = 42 ∧
    (poll r 0 5).1 = none := by
  let old : Cell Nat := ⟨2, 1, 4, 7⟩
  let busy : Cell Nat := ⟨3, 1, 4, 7⟩
  let next : Cell Nat := ⟨3, 5, 9, 42⟩
  let done : Cell Nat := ⟨4, 5, 9, 42⟩
  refine ⟨⟨old, old, next, next, done, .idle old,
    .step (.start old (by decide +revert)) (.step (.body busy (by decide +revert) 5 9 42) (.idle next)),
    .idle next, .step (.publish next (by decide +revert)) (.idle done)⟩, rfl, rfl, rfl, ?_⟩
  simp [poll, old, done]

end NeuralSplice.Seqlock
