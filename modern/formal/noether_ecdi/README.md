# ECDI reference checks with Noether

This optional experiment tests what [Noether](https://github.com/pmocz/noether) can prove about three scalar expressions and one pointwise product from [GraPHIC’s ECDI closure](../../src/cft_revival/pic2d/ecdi_closure.py). The [standalone Lean development](../GraPHICFormal/ECDICorrection.lean) handles the full piecewise function in exact rational arithmetic. Neither the main solver nor its standard proof build depends on JAX or Mathlib.

| Reference expression | Claim and assumptions |
| --- | --- |
| `compact_mach` | For nonnegative Mach number M and M + 300 ≠ 0, M/(M + 300) lies in [0, 1]. |
| `interpolate_knot` | Between adjacent multipliers in [0.5, 1.5], the linear interpolation stays in this interval for t in [0, 1]. The slope and weighted-average forms agree algebraically. |
| `relax_alpha` | Any common interval containing the previous and target coefficients contains the smoothed coefficient for a relaxation rate in [0, 1]. |
| `corrected_frequency` | For arrays of any length, multiplying nonnegative rates and nonnegative multipliers preserves nonnegativity after one rounding in Noether’s abstract format. Inputs must be representable, and results must stay finite. |
| `reversed_slope` | Negative control. Reversing the slope gives −0.5 at (0.5, 1.5, 1), violating the claimed lower bound. |

## Recorded result

[The verification run](RESULTS.txt) proved five statements, with one expected failure, no admitted axioms and no outstanding obligations. Four are scalar real-arithmetic theorems. The fifth uses Noether’s abstract rounding model for multiplication. Rechecking their generated declarations with `#print axioms` reported only Lean’s standard `propext`, `Classical.choice` and `Quot.sound`.

The CPU and JAX comparison used 520 synthetic samples across both smoothing settings, with maximum absolute difference 5.55 × 10⁻¹⁷ in alpha. Noether compared its intermediate representation with JAX on 32 trials per kernel, including the negative control. It also evaluated five primitive operation instances in Lean.

## Reproduce

Run these commands from the repository root on macOS or Linux. Use a separate temporary directory for Noether’s own Lean project. The tested Python version was 3.12. A complete proof run requires [elan](https://github.com/leanprover/elan) with `lake` on PATH and several GB of space for Lean and Mathlib.

```bash
repo="$PWD"
trial=$(mktemp -d)
python3.12 -m venv "$trial/venv"
source "$trial/venv/bin/activate"
python -m pip install noether-jax==0.2.0 jax==0.12.1 numpy==2.5.5
cp modern/formal/noether_ecdi/*.py "$trial/"
cd "$trial"
export JAX_ENABLE_X64=1
PYTHONPATH="$repo/modern/src" python check_reference.py
noether validate ecdi.py --no-lean
```

The first check uses synthetic inputs. It exercises all four segments of the spline, including its three interior knots, against the actual CPU implementation, with and without temporal smoothing. Both sides use the same pre-correction diagnostics. The second compares Noether’s intermediate representation with JAX on random inputs. These two checks alone establish no theorem.

```bash
noether init
noether check ecdi.py --ledger --no-cache
noether validate ecdi.py
```

Read the ledger and inspect `lean/Noether/Generated/`. A skipped check, a possibly vacuous claim or merely emitting a Lean statement does not count as a proof. Only the deliberately reversed slope should fail. Re-run in a fresh directory after changing these expressions, the runtime, or Noether.

## Scope

The expressions in [ecdi.py](ecdi.py) are independent JAX references. Their proofs rely on Noether’s translation. Segment selection, configuration validation, GPU compilation, and transport accuracy lie outside these statements. Only the product has a rounding guarantee. In particular, the proof assumes a nonnegative multiplier, without certifying that a rounded interpolation will produce one. The multipliers in [check_reference.py](check_reference.py) are test fixtures, with no fitted model or physical accuracy claim.
