"""Check the sign-off reduction on synthetic arrays, without a GPU or private data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from modern.scripts.audit_resolved_archive import COHORT, SETTINGS, audit_archive, audit_design


def _fixture(folder: Path, name: str, *, bad: str = "") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    r = np.arange(33, dtype=np.float32) * 0.001
    z = np.arange(65, dtype=np.float32) * 0.001
    shape = (r.size, z.size)
    density = np.zeros(shape, dtype=np.float32)
    b = np.full(shape, 200, dtype=np.float32)
    diagnostic = np.zeros(shape, dtype=np.float32)
    baseline = np.full(shape, 0.008, dtype=np.float32)
    # Three nodes with volume × density weights proportional to 1, 8 and 4.
    density[0, 40] = density[1, 40] = 2e15
    density[1, 20] = 1e15
    diagnostic[0, 40], diagnostic[1, 40], diagnostic[1, 20] = 0.02, 0.09, 0.04
    # These must be masked even though the archived diagnostic is nonzero.
    density[2, 40], density[3, 40], b[3, 40] = 5e13, 2e15, 1.9
    diagnostic[2:4, 40] = 2
    if bad == "floor":
        baseline[1, 20] = 0.01
    if bad == "nonfinite":
        diagnostic[0, 40] = np.nan
    if bad == "empty":
        density[:, 40] = 0
    np.savez(
        folder / f"{name}_3d3v.npz",
        r_m=r,
        z_m=z,
        z_exit_m=np.float32(0.05),
        b_mag_mt=b,
        ne_avg=density,
        alpha_eff_avg=diagnostic,
        alpha_ecdi_avg=baseline,
    )
    meta = {
        **SETTINGS,
        "design_id": name,
        "history": [{"step": step} for step in [1, *range(1000, 40001, 1000)]],
        "b_peak_mt": 200,
        "z_exit_mm": 50,
    }
    global_mean = 0.04 if bad == "empty" else (0.02 + 8 * 0.09 + 4 * 0.04) / 13
    for region, value in (("global", global_mean), ("exit_cusp", (0.02 + 8 * 0.09) / 9)):
        meta[f"late_alpha_eff_{region}"] = round(value, 5)
        meta[f"late_alpha_ecdi_{region}"] = 0.008
        meta[f"ratio_3d3v_to_ecdi_{region}"] = round(value / 0.008, 3)
    if bad == "metadata":
        meta["prescribed_alpha"] = 0.01
    if bad == "cadence":
        meta["history"].pop()
    if bad == "summary":
        meta["late_alpha_eff_exit_cusp"] = 0.5
    (folder / f"{name}_3d3v.json").write_text(json.dumps(meta))


def test_cylindrical_weighting_masks_hashes_and_repeat_exclusion(tmp_path: Path) -> None:
    for folder, names in COHORT.items():
        for name in names:
            _fixture(tmp_path / folder, name)
    repeats = tmp_path / "cft_hempt_cleanv2_s3_3d3v_modes"
    _fixture(repeats, "cv2_16d_s2_084", bad="summary")
    result = audit_archive(tmp_path)
    assert len({row["design_id"] for row in result["designs"]}) == len(result["designs"]) == 6
    assert str(tmp_path) not in json.dumps(result)
    assert 0.012 < result["fixed_input_mean_upper_bound"] < 0.012000003
    row = result["designs"][0]
    assert row["global"]["active_nodes"] == 3
    assert row["exit_cusp"]["active_nodes"] == 2
    assert row["global"]["alpha_eff"] == pytest.approx(0.9 / 13)
    assert row["exit_cusp"]["ratio"] == pytest.approx((0.74 / 9) / 0.008)
    for ext in ("json", "npz"):
        path = tmp_path / next(iter(COHORT)) / f"{row['design_id']}_3d3v.{ext}"
        assert row[f"{ext}_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("metadata", "unexpected sign-off"),
        ("cadence", "cadence"),
        ("floor", "closure floor"),
        ("nonfinite", "invalid alpha_eff"),
        ("empty", "empty exit_cusp"),
        ("summary", "disagrees"),
    ],
)
def test_invalid_archive_rejected(tmp_path: Path, bad: str, message: str) -> None:
    _fixture(tmp_path, "example", bad=bad)
    with pytest.raises(ValueError, match=message):
        audit_design(tmp_path, "example")
