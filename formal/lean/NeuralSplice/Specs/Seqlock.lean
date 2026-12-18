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

/-- Only sampled fields enter the decision. The second result counts reader
    loads in this projection, not elapsed time or writer progress. -/
def poll (t : Trace D) (epoch now : Nat) : Option D × Nat :=
  if t.first.seq = 0 ∨ t.first.seq % 2 = 1 then (none, 1)
  else if t.first.seq ≠ t.last.seq ∨ t.i.issued < epoch ∨ now < t.i.issued ∨ t.e.expires < now
       then (none, 5) else (some t.v.val, 5)


def Claims.Between.mono (h : Between a b) : Prop := a.seq ≤ b.seq

def Claims.stable_interval (h : Between a b) (even : a.seq % 2 = 0)
    (same : a.seq = b.seq) : Prop :=
  a = b

def Claims.no_tear (even : t.first.seq % 2 = 0) (same : t.first.seq = t.last.seq) : Prop :=
  t.first = t.i ∧ t.first = t.e ∧ t.first = t.v ∧ t.first = t.last

def Claims.read_linearizes {value : D} (ok : (poll t epoch now).1 = some value) : Prop :=
  value = t.first.val ∧ t.first.seq ≠ 0 ∧ t.first.seq % 2 = 0 ∧
    epoch ≤ t.first.issued ∧ t.first.issued ≤ now ∧ now ≤ t.first.expires

def Claims.fallback_bound (localPolicy : D)
    (bad : t.first.seq = 0 ∨ t.first.seq % 2 = 1 ∨ t.first.seq ≠ t.last.seq ∨
      t.i.issued < epoch ∨ now < t.i.issued ∨ t.e.expires < now) : Prop :=
  (poll t epoch now).1 = none ∧
    (poll t epoch now).1.getD localPolicy = localPolicy ∧
    (poll t epoch now).2 ≤ 5

def Claims.deliver (ready : t.first.seq ≠ 0) (even : t.first.seq % 2 = 0)
    (same : t.first.seq = t.last.seq) (current : epoch ≤ t.first.issued)
    (started : t.first.issued ≤ now) (alive : now ≤ t.first.expires) : Prop :=
  (poll t epoch now).1 = some t.first.val


end NeuralSplice.Seqlock
