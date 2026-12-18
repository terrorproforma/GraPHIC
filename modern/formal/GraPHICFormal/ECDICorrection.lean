/-
  Optional ECDI transport correction in pic2d/ecdi_closure.py.

  The input is the nonnegative electron drift Mach number. The uncorrected
  collision rate and gyrofrequency are inputs here, so the proof does not
  require a rational representation of square roots or fractional powers.
  All arithmetic after those inputs is exact Rat arithmetic. These bounds
  do not cover floating-point rounding or establish empirical accuracy.
-/
import Std

namespace GraPHICFormal.ECDICorrection

/-- Multipliers at x = 0, 1/4, 1/2, 3/4, 1 in that order. -/
structure Knots where
  k0 : Rat
  k1 : Rat
  k2 : Rat
  k3 : Rat
  k4 : Rat

/-- Both endpoints retain the original rate. The interior ordinates are trainable. -/
def Valid (k : Knots) : Prop :=
  k.k0 = 1 ∧ k.k4 = 1 ∧
  (1 / 2 ≤ k.k1 ∧ k.k1 ≤ 3 / 2) ∧
  (1 / 2 ≤ k.k2 ∧ k.k2 ≤ 3 / 2) ∧
  (1 / 2 ≤ k.k3 ∧ k.k3 ≤ 3 / 2)

instance (k : Knots) : Decidable (Valid k) := by
  unfold Valid
  infer_instance

/-- m is the electron drift Mach number M divided by 300. -/
def compactify (m : Rat) : Rat := m / (1 + m)

theorem compactify_bounds (m : Rat) (hm : 0 ≤ m) :
    0 ≤ compactify m ∧ compactify m < 1 := by
  have hp : 0 < 1 + m := by grind
  unfold compactify
  constructor
  · rw [Rat.div_def]
    have hi := Rat.inv_pos.mpr hp
    exact Rat.mul_nonneg hm (by grind)
  · exact (Rat.div_lt_iff hp).mpr (by grind)

/-- Affine interpolation, also used in the Warp evaluator. -/
def lerp (a b t : Rat) : Rat := a + (b - a) * t

private theorem convex_bounds {lo hi a b t : Rat}
    (ha : lo ≤ a ∧ a ≤ hi) (hb : lo ≤ b ∧ b ≤ hi)
    (ht : 0 ≤ t ∧ t ≤ 1) :
    lo ≤ lerp a b t ∧ lerp a b t ≤ hi := by
  have hc : 0 ≤ 1 - t := by grind
  have h1 := Rat.mul_le_mul_of_nonneg_left ha.1 hc
  have h2 := Rat.mul_le_mul_of_nonneg_left hb.1 ht.1
  have h3 := Rat.mul_le_mul_of_nonneg_left ha.2 hc
  have h4 := Rat.mul_le_mul_of_nonneg_left hb.2 ht.1
  unfold lerp
  grind

/-- u = 4x. At an interior knot the interval on the right is selected. -/
def spline (k : Knots) (u : Rat) : Rat :=
  if u < 1 then lerp k.k0 k.k1 u
  else if u < 2 then lerp k.k1 k.k2 (u - 1)
  else if u < 3 then lerp k.k2 k.k3 (u - 2)
  else lerp k.k3 k.k4 (u - 3)

def multiplier (k : Knots) (m : Rat) : Rat := spline k (4 * compactify m)

/-- Includes the high Mach endpoint x = 1 of the closed interpolation domain. -/
theorem spline_bounds (k : Knots) (hk : Valid k) (u : Rat) (hu : 0 ≤ u ∧ u ≤ 4) :
    1 / 2 ≤ spline k u ∧ spline k u ≤ 3 / 2 := by
  obtain ⟨h0, h4, h1, h2, h3⟩ := hk
  have h0' : 1 / 2 ≤ k.k0 ∧ k.k0 ≤ 3 / 2 := by rw [h0]; grind
  have h4' : 1 / 2 ≤ k.k4 ∧ k.k4 ≤ 3 / 2 := by rw [h4]; grind
  unfold spline
  split
  · exact convex_bounds h0' h1 (by grind)
  split
  · exact convex_bounds h1 h2 (by grind)
  split
  · exact convex_bounds h2 h3 (by grind)
  · exact convex_bounds h3 h4' (by grind)

theorem multiplier_bounds (k : Knots) (hk : Valid k) (m : Rat) (hm : 0 ≤ m) :
    1 / 2 ≤ multiplier k m ∧ multiplier k m ≤ 3 / 2 := by
  have hx := compactify_bounds m hm
  exact spline_bounds k hk _ (by grind)

theorem spline_endpoints (k : Knots) (hk : Valid k) :
    spline k 0 = 1 ∧ spline k 4 = 1 := by
  obtain ⟨h0, h4, _⟩ := hk
  unfold spline lerp
  grind

/-- Fixed ReLU features at u = 0, 1, 2, 3 with second differences of knot
    values as the interior hinge weights. -/
def reluModel (k : Knots) (u : Rat) : Rat :=
  k.k0 + (k.k1 - k.k0) * max 0 u +
    (k.k2 - 2 * k.k1 + k.k0) * max 0 (u - 1) +
    (k.k3 - 2 * k.k2 + k.k1) * max 0 (u - 2) +
    (k.k4 - 2 * k.k3 + k.k2) * max 0 (u - 3)

/-- The piecewise evaluator and the ReLU network agree for any ordinates. -/
theorem relu_equivalent (k : Knots) (u : Rat) (hu : 0 ≤ u) :
    reluModel k u = spline k u := by
  unfold reluModel spline lerp
  split <;> grind

/-- Physical drift Mach input, matching the runtime normalization. -/
def physicalMultiplier (k : Knots) (M : Rat) : Rat :=
  spline k (4 * (M / (M + 300)))

theorem physical_multiplier_eq (k : Knots) (M : Rat) (hM : 0 ≤ M) :
    physicalMultiplier k M = multiplier k (M / 300) := by
  have h1 : M + 300 ≠ 0 := by grind
  have h2 : 1 + M / 300 ≠ 0 := by grind
  have hx : M / (M + 300) = (M / 300) / (1 + M / 300) := by grind
  unfold physicalMultiplier multiplier compactify
  rw [hx]

theorem physical_multiplier_bounds (k : Knots) (hk : Valid k) (M : Rat) (hM : 0 ≤ M) :
    1 / 2 ≤ physicalMultiplier k M ∧ physicalMultiplier k M ≤ 3 / 2 := by
  rw [physical_multiplier_eq k M hM]
  exact multiplier_bounds k hk _ (by grind)

/-- Collision frequency before conversion to alpha and before any clamping. -/
def correctedRate (k : Knots) (M nu0 : Rat) : Rat := nu0 * physicalMultiplier k M

theorem corrected_rate_bounds (k : Knots) (hk : Valid k) (M nu0 : Rat)
    (hM : 0 ≤ M) (hnu : 0 ≤ nu0) :
    nu0 * (1 / 2) ≤ correctedRate k M nu0 ∧ correctedRate k M nu0 ≤ nu0 * (3 / 2) := by
  have h := physical_multiplier_bounds k hk M hM
  exact ⟨Rat.mul_le_mul_of_nonneg_left h.1 hnu, Rat.mul_le_mul_of_nonneg_left h.2 hnu⟩

theorem corrected_rate_nonneg (k : Knots) (hk : Valid k) (M nu0 : Rat)
    (hM : 0 ≤ M) (hnu : 0 ≤ nu0) : 0 ≤ correctedRate k M nu0 := by
  have h := physical_multiplier_bounds k hk M hM
  exact Rat.mul_nonneg hnu (by grind)

theorem corrected_rate_zero (k : Knots) (M : Rat) : correctedRate k M 0 = 0 := by
  unfold correctedRate
  grind

/-- Clipping to the same nonnegative interval cannot amplify the maximum
    relative change of a nonnegative input, even if it lies outside that interval. -/
theorem clipped_multiplier_bounds (lo hi x c : Rat) (hlo : 0 ≤ lo) (hh : lo ≤ hi)
    (hx : 0 ≤ x) (hc : 1 / 2 ≤ c ∧ c ≤ 3 / 2) :
    (1 / 2) * min hi (max lo x) ≤ min hi (max lo (c * x)) ∧
    min hi (max lo (c * x)) ≤ (3 / 2) * min hi (max lo x) := by
  have h1 := Rat.mul_le_mul_of_nonneg_right hc.1 hx
  have h2 := Rat.mul_le_mul_of_nonneg_right hc.2 hx
  grind

/-- One grid node at one time. The Boolean combines mask, density and field tests. -/
structure Sample where
  active : Bool
  mach : Rat
  nu0 : Rat
  omegaCE : Rat

def target (k : Knots) (lo hi : Rat) (s : Sample) : Rat :=
  if s.active then
    min hi (max lo (correctedRate k s.mach s.nu0 / max s.omegaCE 1))
  else lo

/-- This guarantee relies only on clipping. Unlike the pre-clamp rate bound,
    it even holds for invalid knots and is no evidence of fit quality. -/
theorem target_bounds (k : Knots) (lo hi : Rat) (h : lo ≤ hi) (s : Sample) :
    lo ≤ target k lo hi s ∧ target k lo hi s ≤ hi := by
  unfold target
  split <;> grind

theorem zero_rate_target (k : Knots) (lo hi : Rat) (hlo : 0 ≤ lo) (h : lo ≤ hi)
    (s : Sample) (hzero : s.nu0 = 0) : target k lo hi s = lo := by
  unfold target
  rw [hzero, corrected_rate_zero]
  grind

/-- Analytic ECDI target with the correction disabled. -/
def baseline (lo hi : Rat) (s : Sample) : Rat :=
  if s.active then min hi (max lo (s.nu0 / max s.omegaCE 1)) else lo

/-- Active and inactive nodes satisfy the same multiplicative bounds relative
    to the original closure on the *same* local sample. -/
theorem target_relative_bounds (k : Knots) (hk : Valid k) (lo hi : Rat)
    (hlo : 0 ≤ lo) (h : lo ≤ hi) (s : Sample) (hm : 0 ≤ s.mach) (hn : 0 ≤ s.nu0) :
    (1 / 2) * baseline lo hi s ≤ target k lo hi s ∧
    target k lo hi s ≤ (3 / 2) * baseline lo hi s := by
  unfold baseline target
  split
  · have hx : 0 ≤ s.nu0 / max s.omegaCE 1 := by
      have hp : 0 < max s.omegaCE 1 := by grind
      have hi' := Rat.inv_pos.mpr hp
      rw [Rat.div_def]
      exact Rat.mul_nonneg hn (by grind)
    have heq : correctedRate k s.mach s.nu0 / max s.omegaCE 1 =
        physicalMultiplier k s.mach * (s.nu0 / max s.omegaCE 1) := by
      unfold correctedRate
      rw [Rat.div_def, Rat.div_def]
      grind
    rw [heq]
    exact clipped_multiplier_bounds lo hi _ _ hlo h hx (physical_multiplier_bounds k hk _ hm)
  · grind

/-- Temporal relaxation. Set r = 1 for unsmoothed updates. -/
def update (k : Knots) (lo hi r prev : Rat) (s : Sample) : Rat :=
  (1 - r) * prev + r * target k lo hi s

theorem update_bounds (k : Knots) (lo hi r prev : Rat) (s : Sample)
    (h : lo ≤ hi) (hr : 0 ≤ r ∧ r ≤ 1) (hp : lo ≤ prev ∧ prev ≤ hi) :
    lo ≤ update k lo hi r prev s ∧ update k lo hi r prev s ≤ hi := by
  have heq : update k lo hi r prev s = lerp prev (target k lo hi s) r := by
    unfold update lerp
    grind
  rw [heq]
  exact convex_bounds hp (target_bounds k lo hi h s) hr

/-- Every finite sequence of samples, including changes of active mask. -/
theorem trajectory_bounds (k : Knots) (lo hi r initial : Rat) (samples : List Sample)
    (h : lo ≤ hi) (hr : 0 ≤ r ∧ r ≤ 1) (h0 : lo ≤ initial ∧ initial ≤ hi) :
    let final := samples.foldl (update k lo hi r) initial
    lo ≤ final ∧ final ≤ hi := by
  induction samples generalizing initial with
  | nil => exact h0
  | cons s rest ih => exact ih _ (update_bounds k lo hi r initial s h hr h0)

def baselineUpdate (lo hi r prev : Rat) (s : Sample) : Rat :=
  (1 - r) * prev + r * baseline lo hi s

/-- Frozen-input replay preserves the two-sided comparison through any number
    of updates. This does not compare two self-consistent PIC runs, whose
    samples may diverge after the first update. -/
theorem replay_relative_bounds (k : Knots) (hk : Valid k) (lo hi r a b : Rat)
    (samples : List Sample) (hlo : 0 ≤ lo) (h : lo ≤ hi) (hr : 0 ≤ r ∧ r ≤ 1)
    (h0 : (1 / 2) * b ≤ a ∧ a ≤ (3 / 2) * b)
    (hs : ∀ s ∈ samples, 0 ≤ s.mach ∧ 0 ≤ s.nu0) :
    let corrected := samples.foldl (update k lo hi r) a
    let original := samples.foldl (baselineUpdate lo hi r) b
    (1 / 2) * original ≤ corrected ∧ corrected ≤ (3 / 2) * original := by
  induction samples generalizing a b with
  | nil => exact h0
  | cons s rest ih =>
    have hp := hs s (by simp)
    have ht := target_relative_bounds k hk lo hi hlo h s hp.1 hp.2
    apply ih
    · have hc : 0 ≤ 1 - r := by grind
      have h1 := Rat.mul_le_mul_of_nonneg_left h0.1 hc
      have h2 := Rat.mul_le_mul_of_nonneg_left h0.2 hc
      have h3 := Rat.mul_le_mul_of_nonneg_left ht.1 hr.1
      have h4 := Rat.mul_le_mul_of_nonneg_left ht.2 hr.1
      unfold update baselineUpdate
      grind
    · exact fun t hmem => hs t (List.mem_cons_of_mem _ hmem)

end GraPHICFormal.ECDICorrection
