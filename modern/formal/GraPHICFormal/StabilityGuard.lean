/- Studio stability guard, in exact arithmetic. Only the last trained linear
   layer and its affine calibration are formalized. Inputs are the 32 SiLU
   activations of each fold. Neither hidden layers, sigmoid, floating-point
   evaluation nor correctness of a physical stability prediction are proved.
   See modern/scripts/certify_stability_guard.py for extraction and box check. -/
import Std

namespace GraPHICFormal.StabilityGuard

structure Readout where
  weights : List Rat
  bias : Rat
  scale : Rat
  offset : Rat

-- BEGIN released guard coefficients
-- checkpoint SHA-256 1aa27d11aee91e5893333b3be589fef928ce21ecfc8557ec832928ac31a0281a
def folds : List Readout := [
  ⟨[
    -9208675/134217728, -8470297/67108864, 12832155/67108864, -8948429/67108864,
    -11249067/67108864, -11445575/67108864, 13190547/67108864, -13786593/67108864,
    9700727/67108864, 11660761/67108864, -15744681/268435456, 6809271/134217728,
    5611349/33554432, -15954799/134217728, 2039403/33554432, -8812299/67108864,
    -3372881/67108864, -2918719/33554432, 11271407/268435456, -7158553/33554432,
    12916933/268435456, -10308215/67108864, 1071441/67108864, 10775041/67108864,
    13324681/134217728, 2222747/1073741824, 5451315/33554432, 3165439/16777216,
    11711475/67108864, -3747889/33554432, -4404557/33554432, 12100993/67108864],
    -6093515/67108864, 11608183/16777216, 12883953/8388608⟩,
  ⟨[
    -14654907/268435456, 13733851/4294967296, 9441939/134217728, 2233129/16777216,
    -5968223/134217728, -7006739/33554432, 9697501/134217728, 14404203/134217728,
    1070427/33554432, -2323055/134217728, 9496321/67108864, -3320695/16777216,
    -1198315/8388608, 6796179/33554432, -13271795/67108864, 14417067/1073741824,
    -14201005/134217728, -10088817/268435456, 6244579/33554432, 395755/4194304,
    9936531/67108864, -2205783/16777216, -6054873/67108864, -12290733/134217728,
    7196093/33554432, -9397637/134217728, -15830499/134217728, -6768721/33554432,
    -5789089/33554432, -6985987/268435456, -4288819/2147483648, -4522151/33554432],
    -461269/268435456, 3239859/4194304, 12664471/8388608⟩,
  ⟨[
    -14070365/134217728, 9778847/134217728, -11498111/268435456, 9447869/67108864,
    -3847789/134217728, 9146433/67108864, -12900839/67108864, -13832909/67108864,
    -7212477/67108864, -2481145/33554432, 14061149/67108864, -15973497/134217728,
    -15233295/268435456, 6685327/33554432, -12602983/67108864, -9161339/134217728,
    -2100079/16777216, 8960567/67108864, 11152299/67108864, -12263815/134217728,
    10041011/67108864, -3570071/33554432, 4925559/33554432, 2271261/16777216,
    -12005619/268435456, -3679571/16777216, -2949259/33554432, -692597/4194304,
    -14312599/134217728, 4088807/33554432, 12622345/134217728, -13229263/67108864],
    15671169/268435456, 11806621/16777216, 4880671/4194304⟩,
  ⟨[
    10879681/67108864, 13611485/268435456, 16503853/134217728, 16140649/536870912,
    -7731425/17179869184, -8736709/134217728, -12506005/67108864, -5395851/2147483648,
    -11567295/268435456, -13458435/67108864, 10509533/67108864, 5520785/134217728,
    6928695/67108864, 12516285/67108864, -317299/2097152, -7625587/67108864,
    5918897/67108864, -13118255/67108864, 15012189/67108864, -4681755/33554432,
    1916813/33554432, -15376429/134217728, -2486871/16777216, 10072427/2147483648,
    -6718329/33554432, -5423277/134217728, 419351/4194304, -9617519/67108864,
    -4501445/33554432, -6819023/268435456, -4241863/134217728, 3737825/33554432],
    -11388913/134217728, 12478553/16777216, 9277287/8388608⟩,
  ⟨[
    5523769/33554432, 14672357/134217728, 7476587/33554432, 7207109/33554432,
    16044889/268435456, 4545989/67108864, 14890787/67108864, -15720239/134217728,
    -9196947/268435456, -10282969/67108864, 8578505/134217728, 10699729/67108864,
    -14088189/67108864, -8795879/67108864, 7780825/67108864, 10084565/134217728,
    -13718829/67108864, -9719231/67108864, -11921933/67108864, -8633099/1073741824,
    -13209097/134217728, -6544839/33554432, -13206703/67108864, -12301309/67108864,
    -14246883/67108864, -72593/1048576, -5807997/33554432, -1569217/16777216,
    10107737/268435456, -10763753/134217728, 1077593/33554432, 543389/4194304],
    -15782957/134217728, 3568999/4194304, 886429/524288⟩]
-- END released guard coefficients

/-- Only the first weights.length coordinates are read. -/
def dot : List Rat → (Nat → Rat) → Rat
  | [], _ => 0
  | w :: ws, h => w * h 0 + dot ws (fun i => h (i+1))

def mass : List Rat → Rat
  | [] => 0
  | w :: ws => (if w < 0 then -w else w) + mass ws

def logit (f : Readout) (h : Nat → Rat) : Rat :=
  f.scale * (dot f.weights h + f.bias) + f.offset

/- Kernel checks over all 160 trained weights and the 15 affine constants. -/
set_option maxHeartbeats 1500000 in
theorem released_coefficients :
    folds.length = 5 ∧ ∀ f ∈ folds, f.weights.length = 32 ∧ 0 ≤ f.scale ∧
      f.scale * mass f.weights ≤ 3538 / 1000 ∧
      1 ≤ f.scale * f.bias + f.offset ∧ f.scale * f.bias + f.offset ≤ 16 / 10 := by
  decide +kernel

private theorem dot_upper (ws : List Rat) (x y : Nat → Rat) (ε : Rat)
    (h : ∀ i, i < ws.length → -ε ≤ x i - y i ∧ x i - y i ≤ ε) :
    dot ws x - dot ws y ≤ mass ws * ε := by
  induction ws generalizing x y with
  | nil => simp [dot, mass]; grind
  | cons w ws ih =>
    have hh := h 0 (by simp)
    have tail := ih (fun i => x (i+1)) (fun i => y (i+1))
      (fun i hi => h (i+1) (by simp [hi]))
    simp only [dot, mass]
    split
    · have hw : 0 ≤ -w := by grind
      have head := Rat.mul_le_mul_of_nonneg_left hh.1 hw
      grind
    · have hw : 0 ≤ w := by grind
      have head := Rat.mul_le_mul_of_nonneg_left hh.2 hw
      grind

/-- A uniform perturbation bound after affine calibration, before sigmoid. -/
theorem logit_change (f : Readout) (hf : f ∈ folds) (x y : Nat → Rat) (ε : Rat)
    (he : 0 ≤ ε) (h : ∀ i, i < 32 → -ε ≤ x i - y i ∧ x i - y i ≤ ε) :
    -(3538 / 1000) * ε ≤ logit f x - logit f y ∧
    logit f x - logit f y ≤ (3538 / 1000) * ε := by
  obtain ⟨hw, hs, hm, _, _⟩ := released_coefficients.2 f hf
  have forward := dot_upper f.weights x y ε (by rw [hw]; exact h)
  have reverse := dot_upper f.weights y x ε (by
    rw [hw]
    intro i hi
    have hh := h i hi
    grind)
  have h1 := Rat.mul_le_mul_of_nonneg_left forward hs
  have h2 := Rat.mul_le_mul_of_nonneg_left reverse hs
  have h3 := Rat.mul_le_mul_of_nonneg_right hm he
  unfold logit
  grind

/-- Strict margins protect a per-fold logit threshold. Studio averages
    probabilities, so this does not certify a decision of the ensemble. -/
theorem threshold_preserved (f : Readout) (hf : f ∈ folds) (x y : Nat → Rat) (ε t : Rat)
    (he : 0 ≤ ε) (h : ∀ i, i < 32 → -ε ≤ x i - y i ∧ x i - y i ≤ ε)
    (margin : logit f x > t + 3538 / 1000 * ε ∨ logit f x < t - 3538 / 1000 * ε) :
    (logit f x > t ↔ logit f y > t) := by
  have hc := logit_change f hf x y ε he h
  grind

private theorem dot_zero (ws : List Rat) : dot ws (fun _ => 0) = 0 := by
  induction ws with
  | nil => rfl
  | cons w ws ih => simp [dot, ih]; grind

/-- Conditional on a box enclosing the last SiLU layer. -/
theorem logit_box (f : Readout) (hf : f ∈ folds) (x : Nat → Rat)
    (h : ∀ i, i < 32 → -9 ≤ x i ∧ x i ≤ 9) :
    -34 ≤ logit f x ∧ logit f x ≤ 34 := by
  have hc := logit_change f hf x (fun _ => 0) 9 (by decide) (by intro i hi; have := h i hi; grind)
  obtain ⟨_, _, _, hl, hu⟩ := released_coefficients.2 f hf
  unfold logit at *
  rw [dot_zero] at hc
  grind

end GraPHICFormal.StabilityGuard
