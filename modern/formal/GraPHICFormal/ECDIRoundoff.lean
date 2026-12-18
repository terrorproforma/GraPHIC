/-
  Conditional forward-error analysis of the Warp ECDI multiplier and smoothing.
  Rational values represent finite inputs/results. Each operation has an
  additive residual supplied by the caller. The bounds are independent of a
  specific floating-point format. They do not establish an IEEE rounding
  model, freedom from overflow, or a correspondence with a compiled kernel.
-/
import GraPHICFormal.ECDICorrection

namespace GraPHICFormal.ECDIRoundoff

open GraPHICFormal.ECDICorrection

def Within (x y e : Rat) : Prop := -e ≤ x - y ∧ x - y ≤ e

private theorem product_le (x y a b : Rat)
    (hx : -a ≤ x ∧ x ≤ a) (hy : -b ≤ y ∧ y ≤ b) :
    -(a * b) ≤ x * y ∧ x * y ≤ a * b := by
  have ha : 0 ≤ a := by grind
  have h1 := Rat.mul_le_mul_of_nonneg_left hy.1 ha
  have h2 := Rat.mul_le_mul_of_nonneg_left hy.2 ha
  by_cases h : 0 ≤ y
  · have h3 := Rat.mul_le_mul_of_nonneg_right hx.1 h
    have h4 := Rat.mul_le_mul_of_nonneg_right hx.2 h
    grind
  · have hn : 0 ≤ -y := by grind
    have h3 := Rat.mul_le_mul_of_nonneg_right hx.1 hn
    have h4 := Rat.mul_le_mul_of_nonneg_right hx.2 hn
    grind

/-- Three residuals for subtraction, multiplication and addition, respectively. -/
structure LerpErrors where
  sub : Rat
  mul : Rat
  add : Rat

def LerpErrors.bounded (e : LerpErrors) (δ : Rat) : Prop :=
  Within e.sub 0 δ ∧ Within e.mul 0 δ ∧ Within e.add 0 δ

def evaluatedLerp (e : LerpErrors) (a b t : Rat) : Rat :=
  a + ((b - a + e.sub) * t + e.mul) + e.add

theorem lerp_error (e : LerpErrors) (δ a b t : Rat)
    (he : e.bounded δ) (ht : 0 ≤ t ∧ t ≤ 1) :
    Within (evaluatedLerp e a b t) (lerp a b t) (3 * δ) := by
  unfold LerpErrors.bounded Within at he
  have h := product_le e.sub t δ 1 (by grind) (by grind)
  unfold Within evaluatedLerp lerp
  grind

/-- Distance traversed in a single unit-width segment. -/
private def part (u : Rat) := min 1 (max 0 u)

private theorem part_mono (u v : Rat) (h : u ≤ v) : part u ≤ part v := by
  unfold part
  grind

private theorem parts_sum (u : Rat) (hu : 0 ≤ u ∧ u ≤ 4) :
    part u + part (u - 1) + part (u - 2) + part (u - 3) = u := by
  unfold part
  grind

private theorem spline_parts (k : Knots) (u : Rat) (hu : 0 ≤ u ∧ u ≤ 4) :
    spline k u = k.k0 + (k.k1 - k.k0) * part u + (k.k2 - k.k1) * part (u - 1)
      + (k.k3 - k.k2) * part (u - 2) + (k.k4 - k.k3) * part (u - 3) := by
  unfold spline lerp part
  split <;> grind

private theorem ordered_error (k : Knots) (hk : Valid k) (u v : Rat)
    (hu : 0 ≤ u ∧ u ≤ 4) (hv : 0 ≤ v ∧ v ≤ 4) (h : u ≤ v) :
    Within (spline k v) (spline k u) (v - u) := by
  unfold Valid at hk
  have h1 := part_mono u v h
  have h2 := part_mono (u - 1) (v - 1) (by grind)
  have h3 := part_mono (u - 2) (v - 2) (by grind)
  have h4 := part_mono (u - 3) (v - 3) (by grind)
  have a := product_le (k.k1 - k.k0) (part v - part u) 1 (part v - part u) (by grind) (by grind)
  have b := product_le (k.k2 - k.k1) (part (v-1) - part (u-1)) 1
    (part (v-1) - part (u-1)) (by grind) (by grind)
  have c := product_le (k.k3 - k.k2) (part (v-2) - part (u-2)) 1
    (part (v-2) - part (u-2)) (by grind) (by grind)
  have d := product_le (k.k4 - k.k3) (part (v-3) - part (u-3)) 1
    (part (v-3) - part (u-3)) (by grind) (by grind)
  have su := parts_sum u hu
  have sv := parts_sum v hv
  rw [spline_parts k v hv, spline_parts k u hu]
  unfold Within
  grind

/-- Holds across segment boundaries, including exactly at a knot. -/
theorem spline_nonexpansive (k : Knots) (hk : Valid k) (u v η : Rat)
    (hu : 0 ≤ u ∧ u ≤ 4) (hv : 0 ≤ v ∧ v ≤ 4) (h : Within v u η) :
    Within (spline k v) (spline k u) η := by
  unfold Within at h ⊢
  by_cases huv : u ≤ v
  · have he := ordered_error k hk u v hu hv huv
    unfold Within at he
    grind
  · have he := ordered_error k hk v u hv hu (by grind)
    unfold Within at he
    grind

def evaluatedSpline (e : LerpErrors) (k : Knots) (u : Rat) : Rat :=
  if u < 1 then evaluatedLerp e k.k0 k.k1 u
  else if u < 2 then evaluatedLerp e k.k1 k.k2 (u - 1)
  else if u < 3 then evaluatedLerp e k.k2 k.k3 (u - 2)
  else evaluatedLerp e k.k3 k.k4 (u - 3)

/-- u is the exact compact coordinate, v the implemented coordinate, both
    in [0,4]. Assume correct interval selection for v and exact subtraction
    of the integer segment index. η covers errors upstream of interpolation.
    Weights are shared, as for the quantized dyadic knot values. -/
theorem multiplier_error (k : Knots) (hk : Valid k) (u v η δ : Rat) (e : LerpErrors)
    (hu : 0 ≤ u ∧ u ≤ 4) (hv : 0 ≤ v ∧ v ≤ 4) (h : Within v u η) (he : e.bounded δ) :
    Within (evaluatedSpline e k v) (spline k u) (η + 3 * δ) := by
  have hc := spline_nonexpansive k hk u v η hu hv h
  have hi : Within (evaluatedSpline e k v) (spline k v) (3 * δ) := by
    unfold evaluatedSpline spline
    by_cases h1 : v < 1
    · simp only [ite_eq_left h1]
      exact lerp_error e δ k.k0 k.k1 v he (by grind)
    simp only [ite_eq_right h1]
    by_cases h2 : v < 2
    · simp only [ite_eq_left h2]
      exact lerp_error e δ k.k1 k.k2 (v - 1) he (by grind)
    simp only [ite_eq_right h2]
    by_cases h3 : v < 3
    · simp only [ite_eq_left h3]
      exact lerp_error e δ k.k2 k.k3 (v - 2) he (by grind)
    simp only [ite_eq_right h3]
    exact lerp_error e δ k.k3 k.k4 (v - 3) he (by grind)
  unfold Within at hc hi ⊢
  grind

/-- An exact target, an evaluated target, and residuals of the four
    arithmetic operations in the Warp exponential moving average (EMA). -/
structure Step where
  target : Rat
  observed : Rat
  sub : Rat
  mulPrev : Rat
  mulTarget : Rat
  add : Rat

def Step.bounded (s : Step) (B ζ δ : Rat) : Prop :=
  Within s.target 0 B ∧ Within s.observed s.target ζ ∧
  Within s.sub 0 δ ∧ Within s.mulPrev 0 δ ∧ Within s.mulTarget 0 δ ∧ Within s.add 0 δ

def ema (r prev : Rat) (s : Step) : Rat :=
  (1 - r) * prev + r * s.target

def evaluatedEma (r prev : Rat) (s : Step) : Rat :=
  ((1 - r + s.sub) * prev + s.mulPrev) + (r * s.observed + s.mulTarget) + s.add

private theorem ema_step (r B ζ δ ε a b : Rat) (s : Step)
    (hr : 0 ≤ r ∧ r ≤ 1) (hs : s.bounded B ζ δ)
    (ha : Within a 0 B) (hab : Within b a ε)
    (hbudget : (B + ε + 3) * δ + r * ζ ≤ r * ε) :
    Within (ema r a s) 0 B ∧ Within (evaluatedEma r b s) (ema r a s) ε := by
  unfold Step.bounded Within at hs
  unfold Within at ha hab ⊢
  constructor
  · have p := product_le (1-r) a (1-r) B (by grind) (by grind)
    have q := product_le r s.target r B (by grind) (by grind)
    unfold ema
    grind
  · have p := product_le (1-r) (b-a) (1-r) ε (by grind) hab
    have q := product_le r (s.observed-s.target) r ζ (by grind) hs.2.1
    have e := product_le s.sub b δ (B+ε) (by grind) (by grind)
    unfold evaluatedEma ema
    grind

/-- A step-count independent bound for fixed relaxation r. If exact targets
    and initial state lie in [-B,B], the evaluated targets have absolute
    error ≤ ζ and each EMA operation has absolute error ≤ δ, an initial
    error ≤ ε stays ≤ ε whenever the stated error budget holds. -/
theorem ema_error (r B ζ δ ε a b : Rat) (steps : List Step)
    (hr : 0 ≤ r ∧ r ≤ 1) (hs : ∀ s ∈ steps, s.bounded B ζ δ)
    (ha : Within a 0 B) (hab : Within b a ε)
    (hbudget : (B + ε + 3) * δ + r * ζ ≤ r * ε) :
    Within (steps.foldl (evaluatedEma r) b) (steps.foldl (ema r) a) ε := by
  induction steps generalizing a b with
  | nil => exact hab
  | cons s tail ih =>
    have h := ema_step r B ζ δ ε a b s hr (hs s (by simp)) ha hab hbudget
    exact ih _ _ (fun t ht => hs t (List.mem_cons_of_mem _ ht)) h.1 h.2

end GraPHICFormal.ECDIRoundoff
