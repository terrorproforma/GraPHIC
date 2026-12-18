# Certified closures · research checklist

[Paper PDF](bounded_transport.pdf) · [Reproduction guide](README.md) · [References](SOURCES.md)

**Working question** — Can a small learned correction improve cross-field transport predictions while provably preserving the closure's admissible range?

The analytic solver stays the default. A checked range is a mathematical result. Predictive accuracy needs independent kinetic data. This tracker separates the two.

## Verification and implementation

- [x] Rebuild the original 52 Lean theorems and rerun the four numerical audits.
- [x] Inspect existing resolved runs for usable local targets and identify missing observables.
- [x] Add opt-in bounded Mach correction on NumPy and Warp, including configuration round trips and parity tests.
- [x] Prove interpolation, ReLU equivalence, rate, clamp and smoothing properties in Lean.
- [x] Fit and quantize a candidate, emit a certificate for its exact weights and test rejection of invalid inputs.
- [x] Generate AI Twin postprocessing checks from the implementation and check the five model fingerprints.
- [x] Evaluate Noether on a small numerical kernel and record its actual proof status.
- [x] Add the [CI workflow](../../../.github/workflows/verify-physics.yml) for Lean, source consistency checks, negative controls and CPU tests.
- [ ] Confirm the workflow on a hosted GitHub runner after push.

## Evidence and paper

- [x] Quantify the analytic floor and resolved diagnostic across the six distinct archived designs.
- [x] Add signed friction histories, screening and matched training exports for periodic kinetic boxes.
- [x] Add optional collocated 3D diagnostics and preserve signed terms and masking.
- [x] Run a first local CPU check and verify that startup cannot produce a training label.
- [x] Compile a manuscript with methods, reproducible preliminary results and limitations.
- [x] Preflight [42 CUDA cases](../../scripts/plan_ecdi_study.py), reserving Mach 180 and 500 for evaluation.
- [x] Run the Mach 300 base case with seed 106 on a Spot A100 and replay [all 2,560 samples](pilot/M300_seed106_base/evidence.json). The run completed and failed two screens. No rate was exported.
- [ ] Before scaling up, test whether a longer observation produces a stable signed force at Mach 300. Keep the original 320 ns record and thresholds. Treat any extension as a separate duration study.
- [ ] Collect accepted kinetic rows with independent seeds and verify mesh, timestep and tail sensitivity.
- [ ] Compare the quantized fit with the unchanged analytic model on excluded cases.
- [ ] Check CUDA replay and run paired coupled simulations. Evaluate transport, discharge current, thrust, energy residuals and runtime across held-out designs.
- [ ] Obtain independent experimental validation before any predictive or performance claim.
- [ ] Review authorship, data release and submission venue with the project owner.


## Evidence at this checkpoint

| Check | Outcome | Limits |
| --- | --- | --- |
| [Lean audit](../../scripts/audit_formal_invariants.py) | 82 public theorems, no unfinished proofs or custom axioms | Exact arithmetic or explicit error assumptions |
| [Noether](../../formal/noether_ecdi/RESULTS.txt) | Five properties proved, one intentional failure | Independent JAX references. Only the product includes rounding. |
| [Calibration control](control/fit.json) | Three learned amplitudes and an [exact certificate](control/Candidate.lean) | Manufactured polynomial, zero plasma training rows |
| [Archive](archive_audit.json) | All six global diagnostics exceed the fixed-input ceiling | Unsigned fluctuation proxies, excluded from fitting |
| [Classifier](../../formal/GraPHICFormal/StabilityGuard.lean) | Five released calibrated readouts verified | Applies to logits given hidden features |
| [Study design](../../scripts/plan_ecdi_study.py) | 1 of 42 completed on CUDA, 1 rejected, 41 unrun | Signed force changed by 36.50% (limit 20%). Field growth was 1.289× (required >1.5×). |

Count a kinetic result only after inspecting the rejection reasons, paired mesh and time changes, and seed spread. Preserve missing, rejected and failed results in the record. Do not promote the manufactured control.
