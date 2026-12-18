# GraPHIC Formal Verification Suite (`GraPHICFormal`)

The core Lean project proves mathematical properties of GraPHIC's discrete models. Its rational and integer proofs assume the stated equations and bounds. They do not certify compiled kernels or predict physical accuracy. See the [transport paper and experiment guide](../paper/certified_closures/README.md).

## Requirements & Build

- Lean 4 toolchain pinned in [`lean-toolchain`](lean-toolchain) (`leanprover/lean4:v4.36.0`).
- Pure Lean 4 Core + `Std` (no Mathlib download required for the core project).

```bash
cd modern/formal
lake build
```

## Proved Modules (82 Public Theorems, 0 `sorry`, 0 Custom `axiom`)

1. **`GraPHICFormal/ECsimEnergy.lean`** (`modern/src/cft_revival/pic2d/ecsim_exact.py`)
   - Single-particle & macro-particle implicit-midpoint kinetic energy identities
   - 3D magnetized Boris Lorentz zero-work (`v_bar · (v_bar × B) = 0`) and full 3D magnetized energy identity
   - Orthogonal meridional coordinate rotation speed-squared conservation
   - Strict positive definiteness of the 2D poloidal Boris inverse-rotation tensor `alpha_{p,(r,z)}`
   - Multi-particle adjoint gather/scatter work sum over arbitrary finite particle lists and grids `Fin n`
   - Exact discrete energy conservation `ΔK + ΔU = 0` in both direct `E`-field form and symmetric cylindrical potential `A_vac` form
   - Symmetry and positive semi-definiteness (`v^T M_imp v ≥ 0`) of the implicit particle mass matrix `M_imp`

2. **`GraPHICFormal/Int64Charge.lean`** (`modern/src/cft_revival/pic2d/kernels.py`, `cuda/tile_smem_2d_kernels.cu`)
   - Exact permutation / thread-scheduling invariance of integer fixed-point charge sums and per-node grid accumulation (`List.Perm`)
   - Partition-of-unity & non-negativity for 2D bilinear CIC and 1D/2D quadratic TSC weights
   - Exact zero-drift total charge conservation of GraPHIC's CUDA residual-corner rule (`q11 = S - q00 - q10 - q01`) vs. the `±2` ULP bound of independent 4-corner rounding
   - Signed `Int64` overflow safety across ALL intermediate prefix sums when `|w_p| ≤ S` and `N * S < 2^63`
   - Exact verified per-node particle limits for `FIXED_POINT_BITS = 40` (`S = 2^40`): `N_max = 8,388,607` (`Z = 1`), `N_max = 4,194,303` (`Z = 2`)

3. **`GraPHICFormal/DSTI5Point.lean`** (`modern/src/cft_revival/pic2d/powis2025_penning.py`, `cuda/powis2025_penning_kernels.cu`)
   - Exact 1D discrete summation-by-parts quadratic form `v^T (-L_h v) = (1/h^2) sum (Δv)^2 ≥ 0`
   - Strict positive definiteness & invertibility of 1D and 2D 5-point Dirichlet FD Laplacians
   - Exact algebraic Chebyshev/DST-I recurrence eigenvector proof for 1D 3-point and 2D 5-point stencils (`λ = (4 sin^2(θ_x/2) + 4 sin^2(θ_y/2)) / h^2`)
   - Discrete FD vs. continuous spectral bound `4 sin^2(θ/2) ≤ θ^2` and rational Nyquist ratio `4 / π^2 < 41/100 < 1`
   - Exact Powis 2025 `N = 256` 2D DST-I normalization constant `4 / 256^2 = 1 / 16384`

4. **`GraPHICFormal/SurrogateLaws.lean`** (`surrogate-models/graphic_foundation_loader.py`)
   - Specific impulse positivity `Isp = T / (mdot * g0) > 0`
   - Exact anode efficiency conservation identity `eta_a = T^2 / (2 * mdot * Va * Ia) = (g0 * Isp * T) / (2 * Va * Ia)` (fractional and percentage)
   - Strict anti-monotonicity of uncapped wall lifetime `L_wall = t_wall / e_wall`
   - Guarded denominator positivity for rational inputs, exact identity above clamp floors, and formal proof of the clamp-floor asymmetry at minimum inputs (`mdot = 1e-4 sccm, Va = 1 V, Ia = 0.05 A`)

5. **[ECDICorrection](GraPHICFormal/ECDICorrection.lean)** proves the exact equivalence of a four-hinge ReLU model and a five-knot interpolant, admissible rates, clipping and smoothing. The relative bound holds for identical histories of local inputs.
6. **[ECDIRoundoff](GraPHICFormal/ECDIRoundoff.lean)** bounds interpolation error across segment changes and gives a sufficient error budget for long runs of the relaxation update. It assumes explicit per-operation residual bounds.
7. **[TwinBounds](GraPHICFormal/TwinBounds.lean)** checks a restricted rational translation of the NumPy analytical head. Efficiency requires a power budget. A synthetic counterexample disproves a universal 100% cap. Additional results bound a shifted geometric mean under an exact product hypothesis.
8. **[StabilityGuard](GraPHICFormal/StabilityGuard.lean)** bounds the five final classifier logits using 160 released weights and 15 affine constants. The logit perturbation bound is 3.538 times the maximum change in the last hidden features. It makes no claim about physical discharge stability.

The 82 include public helper results. The [Noether experiment](noether_ecdi/README.md) and [manufactured coefficient certificate](../paper/certified_closures/control/Candidate.lean) are separate. Noether uses an isolated JAX, Mathlib and Lean environment.

## Empirical Audit

From the repository root, check the proofs, four numerical audits and source bindings. Use the optional `--bundle` argument of `audit_twin_bounds.py` and `certify_stability_guard.py` for a fresh model verification.

```bash
python modern/scripts/audit_formal_invariants.py
python modern/scripts/audit_twin_bounds.py
python modern/scripts/certify_stability_guard.py
python modern/scripts/fit_ecdi_correction.py --control --check --out-dir modern/paper/certified_closures/control
```
