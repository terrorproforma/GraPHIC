/-
  Stage 4A v3 output head. Run python modern/scripts/audit_twin_bounds.py
  to compare the extracted definition with the NumPy source. Arithmetic is
  rational. Inputs represent finite values at the *entry* to the analytical
  head (individual member or aggregate). This file does not model IEEE
  rounding, neural network layers, transcendental functions or NaNs.
-/
import Std

namespace GraPHICFormal.TwinBounds

structure Outputs where
  thrust : Rat
  isp : Rat
  angle : Rat
  erosion : Rat
  efficiency : Rat
  lifetime : Rat
  current : Rat

-- BEGIN extracted head
def derive (thrust current angle erosion voltage flow thickness : Rat) : Outputs :=
  let XENON_MASS_KG : Rat := (10900857 / 50000000000000000000000000000000)
  let SCCM_XE_TO_KG_S : Rat := (447796200000000000 * XENON_MASS_KG)
  let G0_M_S2 : Rat := (196133 / 20000)
  let t_mn : Rat := (max thrust 0)
  let ia_a : Rat := (max current (1 / 20))
  let th90 : Rat := angle
  let er : Rat := (max erosion 0)
  let va : Rat := (max voltage 1)
  let mdot : Rat := ((max flow (1 / 10000)) * SCCM_XE_TO_KG_S)
  let wt : Rat := (max thickness (1 / 10))
  let t_n : Rat := (t_mn * (1 / 1000))
  let isp : Rat := (t_n / (max (mdot * G0_M_S2) (1 / 1000000000000)))
  let eta : Rat := ((100 * (t_n * t_n)) / (max (((2 * mdot) * va) * ia_a) (1 / 1000000000000)))
  let life : Rat := (wt / (max er (1 / 100000)))
  ⟨t_mn, isp, th90, er, eta, life, ia_a⟩
-- END extracted head

private theorem nonnegRatio {num den floor : Rat} (hn : 0 ≤ num) (hf : 0 < floor) :
    0 ≤ num / max den floor := by
  have hd : 0 < max den floor := by grind
  rw [Rat.div_def]
  exact Rat.mul_nonneg hn (Rat.le_of_lt (Rat.inv_pos.mpr hd))

private theorem positiveRatio {num den floor : Rat} (hn : 0 < num) (hf : 0 < floor) :
    0 < num / max den floor := by
  have hd : 0 < max den floor := by grind
  rw [Rat.div_def]
  exact Rat.mul_pos hn (Rat.inv_pos.mpr hd)

/-- All four incoming performance values may be arbitrary rationals.
    In particular, the nonnegativity guarantees survive ensemble averaging.
    The head passes the angle through, without any angular constraint. -/
theorem member_and_ensemble_bounds (t i a e v m w : Rat) :
    let y := derive t i a e v m w
    0 ≤ y.thrust ∧ 0 ≤ y.isp ∧ y.angle = a ∧ 0 ≤ y.erosion ∧
    0 ≤ y.efficiency ∧ 0 < y.lifetime ∧ 1 / 20 ≤ y.current := by
  have hw : (0 : Rat) < 1 / 10 := by decide +kernel
  have ht : 0 ≤ max t 0 := by grind
  have htN : 0 ≤ max t 0 * (1 / 1000) := Rat.mul_nonneg ht (by decide +kernel)
  have ht2 := Rat.mul_nonneg htN htN
  have hf : (0 : Rat) < 1 / 1000000000000 := by decide +kernel
  refine ⟨ht, ?_, rfl, ?_, ?_, ?_, ?_⟩
  · exact nonnegRatio htN hf
  · show 0 ≤ max e 0
    grind
  · exact nonnegRatio (Rat.mul_nonneg (by decide +kernel : (0 : Rat) ≤ 100) ht2) hf
  · exact positiveRatio (by grind : 0 < max w (1 / 10)) (by decide +kernel : (0 : Rat) < 1 / 100000)
  · show 1 / 20 ≤ max i (1 / 20)
    grind

/-- The head limits life through a numerical erosion floor (mm/khr).
    This upper bound is conditional on wall thickness, not a lifetime prediction. -/
theorem lifetime_upper (t i a e v m w : Rat) :
    (derive t i a e v m w).lifetime ≤ max w (1 / 10) * 100000 := by
  let den : Rat := max (max e 0) (1 / 100000)
  let wt : Rat := max w (1 / 10)
  have hw : (0 : Rat) < 1 / 10 := by decide +kernel
  have hfloor : (0 : Rat) < 1 / 100000 := by decide +kernel
  have hd : 1 / 100000 ≤ den := by unfold den; grind
  have hpos : 0 < den := by grind
  have hwt : 0 ≤ wt := by unfold wt; grind
  have hx := Rat.mul_le_mul_of_nonneg_left hd (Rat.mul_nonneg hwt (by decide +kernel : (0 : Rat) ≤ 100000))
  change wt / den ≤ wt * 100000
  by_cases h : wt * 100000 < wt / den
  · have hh := Rat.mul_lt_mul_of_pos_right h hpos
    rw [Rat.div_mul_cancel (by grind)] at hh
    grind
  · grind

private theorem efficiency_iff (sq den : Rat) (hd : 0 < den) :
    100 * sq / den ≤ 100 ↔ sq ≤ den := by
  have cancel := Rat.div_mul_cancel (a := 100 * sq) (b := den) (by grind)
  constructor
  · intro h
    have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt hd)
    grind
  · intro h
    by_cases hlt : 100 < 100 * sq / den
    · have := Rat.mul_lt_mul_of_pos_right hlt hd
      grind
    · grind

/-- Exact feasibility test, with the same current and denominator floors as
    the executable head. T in newtons must satisfy the guarded power budget. -/
theorem efficiency_budget (t i a e v m w : Rat) :
    let tN := max t 0 * (1 / 1000)
    let mdot := max m (1 / 10000) * (447796200000000000 *
        (10900857 / 50000000000000000000000000000000))
    (derive t i a e v m w).efficiency ≤ 100 ↔
      tN * tN ≤ max (2 * mdot * max v 1 * max i (1 / 20)) (1 / 1000000000000) := by
  have hf : (0 : Rat) < 1 / 1000000000000 := by decide +kernel
  have hp (x : Rat) : 0 < max x (1 / 1000000000000) := by grind
  exact efficiency_iff _ _ (hp _)

/-- A universal efficiency ≤ 100% statement for the head would be false.
    This synthetic input does not assert reachability by any released network. -/
theorem efficiency_exceeds_100_example :
    100 < (derive 20 1 45 1 300 1 1).efficiency := by decide +kernel

private theorem product_bounds (lo hi : Rat) (xs : List Rat) (hl : 0 ≤ lo)
    (hh : 0 ≤ hi) (hx : ∀ x ∈ xs, lo ≤ x ∧ x ≤ hi) :
    lo ^ xs.length ≤ xs.prod ∧ xs.prod ≤ hi ^ xs.length := by
  induction xs with
  | nil => simp [Rat.pow_zero]
  | cons a xs ih =>
    have ⟨ha, hb⟩ := hx a (by simp)
    have ⟨h1, h2⟩ := ih (fun x h => hx x (by simp [h]))
    rw [List.length_cons, List.prod_cons, Rat.pow_succ, Rat.pow_succ, Rat.mul_comm a]
    have h0 := Rat.le_trans hl ha
    exact ⟨Rat.le_trans (Rat.mul_le_mul_of_nonneg_left ha (Rat.pow_nonneg hl))
                        (Rat.mul_le_mul_of_nonneg_right h1 h0),
           Rat.le_trans (Rat.mul_le_mul_of_nonneg_right h2 h0)
                        (Rat.mul_le_mul_of_nonneg_left hb (Rat.pow_nonneg hh))⟩

private theorem power_order (x y : Rat) (n : Nat) (hx : 0 ≤ x) (hy : 0 ≤ y)
    (h : x ^ (n + 1) ≤ y ^ (n + 1)) : x ≤ y := by
  have hpow : y ≤ x → y ^ n ≤ x ^ n := by
    intro hle
    clear h
    induction n with
    | zero => simp [Rat.pow_zero]
    | succ n ih =>
      rw [Rat.pow_succ, Rat.pow_succ]
      exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right ih hy)
                         (Rat.mul_le_mul_of_nonneg_left hle (Rat.pow_nonneg hx))
  by_cases hgt : y < x
  · have hpos : 0 < x := by grind
    have hlt := Rat.mul_lt_mul_of_pos_left hgt (Rat.pow_pos (n := n) hpos)
    have hle := Rat.mul_le_mul_of_nonneg_right (hpow (Rat.le_of_lt hgt)) hy
    rw [Rat.pow_succ, Rat.pow_succ] at h
    grind
  · grind

/-- The two aggregation paths use a geometric mean after shifting nonnegative
    member values by 1 (thrust/current) or 1e-4 (erosion). If their shifted
    output obeys the exact product equation, it cannot escape member bounds.
    Applies to five members or any nonempty list. Conditional on the root
    relation over Rat; it does not establish root existence, nor verify exp,
    log or their rounded implementations. -/
theorem shifted_mean_bounds (lo hi shift result first : Rat) (rest : List Rat)
    (hl : 0 ≤ lo) (hs : 0 < shift) (hr : 0 ≤ result + shift)
    (hm : ∀ x ∈ first :: rest, lo ≤ x ∧ x ≤ hi)
    (hroot : (result + shift) ^ (rest.length + 1) =
      ((first :: rest).map (fun x => x + shift)).prod) :
    lo ≤ result ∧ result ≤ hi := by
  have hf := hm first (by simp)
  have hl' : 0 ≤ lo + shift := by grind
  have hh' : 0 ≤ hi + shift := by grind
  have hp := product_bounds (lo + shift) (hi + shift)
    ((first :: rest).map (fun x => x + shift)) hl' hh' (by
      intro x hx
      obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
      have h := hm y hy
      grind)
  rw [List.length_map, List.length_cons, ← hroot] at hp
  have h1 := power_order _ _ _ hl' hr hp.1
  have h2 := power_order _ _ _ hr hh' hp.2
  grind

end GraPHICFormal.TwinBounds
