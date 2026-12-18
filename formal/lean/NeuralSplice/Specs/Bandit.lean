/- Exact arithmetic model of the Neural Reflex per-pull updates, not an f32
   rounding, regret or action-selection theorem. Reward and mass use a common
   denominator. The log/sqrt factor depends on masses only; treat that factor
   as an arbitrary fixed rational when changing the reward unit. -/
namespace NeuralSplice.Bandit

structure Arm where
  reward : Nat
  mass : Nat
  den : Nat

def observe (a : Arm) (pulled : Bool) (r : Nat) : Arm :=
  if pulled then ⟨9*a.reward + 10*a.den*r, 9*a.mass + 10*a.den, 10*a.den⟩ else a

def scale (k : Nat) (a : Arm) : Arm := ⟨k*a.reward, a.mass, a.den⟩

/-- With a common score denominator, scale both the measured rate and retry
    floor, and the best rate used in the exploration bonus. -/
def score (mean retry best u v : Nat) := max mean retry * v + best * u

/-- Regime shift halves both weights, preserving their ratio. -/
def shift (a : Arm) : Arm := { a with den := 2*a.den }


def Claims.idle (a : Arm) (r : Nat) : Prop :=
  observe a false r = a

def Claims.unit_change (k r : Nat) (a : Arm) (p : Bool) : Prop :=
  observe (scale k a) p (k*r) = scale k (observe a p r)

def Claims.score_units (mean retry best u v k : Nat) : Prop :=
  score (k*mean) (k*retry) (k*best) u v = k * score mean retry best u v

def Claims.shift_mean (a : Arm) : Prop :=
  (shift a).reward * a.mass = a.reward * (shift a).mass


end NeuralSplice.Bandit

namespace NeuralSplice.Wht

/-- Unnormalized Walsh-Hadamard butterfly over `2^n` Int samples. -/
def wht : Nat → List Int → List Int
  | 0, xs => xs
  | (k+1), xs =>
    (wht k (xs.take (2 ^ k))).zipWith (· + ·) (wht k (xs.drop (2 ^ k)))
      ++ (wht k (xs.take (2 ^ k))).zipWith (· - ·) (wht k (xs.drop (2 ^ k)))


def Claims.zip_pp (x1 y1 x2 y2 : List Int) : Prop :=
  (x1.zipWith (· + ·) y1).zipWith (· + ·) (x2.zipWith (· + ·) y2)
    = (x1.zipWith (· + ·) x2).zipWith (· + ·) (y1.zipWith (· + ·) y2)

def Claims.zip_pm (x1 y1 x2 y2 : List Int) : Prop :=
  (x1.zipWith (· + ·) y1).zipWith (· - ·) (x2.zipWith (· + ·) y2)
    = (x1.zipWith (· - ·) x2).zipWith (· + ·) (y1.zipWith (· - ·) y2)

def Claims.zip_mp (x1 y1 x2 y2 : List Int) : Prop :=
  (x1.zipWith (· - ·) y1).zipWith (· + ·) (x2.zipWith (· - ·) y2)
    = (x1.zipWith (· + ·) x2).zipWith (· - ·) (y1.zipWith (· + ·) y2)

def Claims.zip_mm (x1 y1 x2 y2 : List Int) : Prop :=
  (x1.zipWith (· - ·) y1).zipWith (· - ·) (x2.zipWith (· - ·) y2)
    = (x1.zipWith (· - ·) x2).zipWith (· - ·) (y1.zipWith (· - ·) y2)

def Claims.zip_pair_add {a b : List Int} (hlen : a.length = b.length) : Prop :=
  (a.zipWith (· + ·) b).zipWith (· + ·) (a.zipWith (· - ·) b)
    = a.map (2 * ·)

def Claims.zip_pair_sub {a b : List Int} (hlen : a.length = b.length) : Prop :=
  (a.zipWith (· + ·) b).zipWith (· - ·) (a.zipWith (· - ·) b)
    = b.map (2 * ·)

def Claims.wht_len {n : Nat} {xs : List Int} (h : xs.length = 2 ^ n) : Prop :=
  (wht n xs).length = 2 ^ n

def Claims.wht_add {k : Nat} {a b : List Int}
    (ha : a.length = 2 ^ k) (hb : b.length = 2 ^ k) : Prop :=
  wht k (a.zipWith (· + ·) b)
    = (wht k a).zipWith (· + ·) (wht k b)

def Claims.wht_sub {k : Nat} {a b : List Int}
    (ha : a.length = 2 ^ k) (hb : b.length = 2 ^ k) : Prop :=
  wht k (a.zipWith (· - ·) b)
    = (wht k a).zipWith (· - ·) (wht k b)

def Claims.wht_involution {n : Nat} {xs : List Int} (h : xs.length = 2 ^ n) : Prop :=
  wht n (wht n xs) = xs.map (· * (2 : Int) ^ n)


end NeuralSplice.Wht
