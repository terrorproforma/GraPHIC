"""Negative controls for the v3 source-to-Lean bridge. Torch and weights optional."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# MDO/scripts is a separate package and can shadow the modern script directory.
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
audit = SimpleNamespace(**runpy.run_path(str(SCRIPTS / "audit_twin_bounds.py")))


def test_extracted_head_in_lean() -> None:
    source = audit.LOADER.read_text(encoding="utf-8")
    lean = audit.LEAN.read_text(encoding="utf-8")
    audit.check_head(source, lean)
    with pytest.raises(ValueError, match="differs"):
        audit.check_head(source, lean.replace("max thrust 0", "max thrust 1"))
    with pytest.raises(ValueError, match="Unsupported constant"):
        audit.check_head(source + "\nG0_M_S2 *= 2\n", lean)
    # Preserve source decimals, including the 2.1801714e-25 xenon mass constant.
    assert "(10900857 / 50000000000000000000000000000000)" in audit.emit(source)


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ("1e-12", "1e-10"),
        ("fund[:, 0]", "fund[:, 1]"),
        ("gp[:, 9]", "gp[:, 1]"),
        ("1e-3", "1e-4"),
        ("100.0 * (t_n ** 2)", "10.0 * (t_n ** 2)"),
        ("G0_M_S2 = 9.80665", "G0_M_S2 = 10.0"),
        ("[t_mn, isp, th90", "[isp, t_mn, th90"),
        ("axis=1)", "axis=0)"),
        ("np.maximum(fund", "np.minimum(fund"),
        ("t_n ** 2", "t_n ** 3"),
    ],
)
def test_stale_or_unsupported_head_rejected(original: str, replacement: str) -> None:
    source = audit.LOADER.read_text(encoding="utf-8")
    mutated = source.replace(original, replacement, 1)
    assert mutated != source
    with pytest.raises(ValueError, match="differs|Unsupported|Unexpected"):
        audit.check_head(mutated, audit.LEAN.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("path", "method"),
    [
        (audit.LOADER, "Stage4AV3Ensemble.predict_tensors"),
        (audit.STUDIO, "_SurrogateService.predict"),
    ],
)
def test_two_production_paths_reject_decoder_or_aggregation_edits(path: Path, method: str) -> None:
    source = path.read_text(encoding="utf-8")
    assert audit.check_prediction(source, method) == audit.PREDICTION_SHA[method]
    for mutated in (
        source.replace("12.0)).clamp_min", "20.0)).clamp_min"),
        source.replace("np.log1p(", "np.log("),
    ):
        with pytest.raises(ValueError, match="Review aggregation"):
            audit.check_prediction(mutated, method)


def test_false_model_receipt_rejected(tmp_path: Path) -> None:
    fake = tmp_path / "graphic-ai-twin-v3.zip"
    fake.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="archive digest"):
        audit.check_bundle(fake)
    for name in audit.MEMBERS:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Public model file changed"):
        audit.check_bundle(tmp_path)


def test_numpy_witnesses_match_rational_claims() -> None:
    original = runpy.run_path(str(SCRIPTS / "audit_formal_invariants.py"))
    derive, _, sccm_kg_s, _, _ = original["_load_derive_analytical"]()
    # Synthetic finite head values, independent of neural-net attainability.
    fund = np.array([[20, 1, 45, 1], [-1, -1, 190, -1], [1, 1, 45, 1]], dtype=float)
    gp = np.zeros((len(fund), 27))
    gp[:, 0] = 300
    gp[:, 1] = gp[:, 9] = 1
    gp[1, :] = -1
    out = derive(fund, gp)
    assert out[0, 4] > 100 and out[2, 4] < 100
    assert out[0, 4] == pytest.approx(100 * 0.020**2 / (2 * sccm_kg_s * 300))
    np.testing.assert_allclose(out[1], [0, 0, 190, 0, 0, 10000, 0.05])
