"""Collocated 3D3V capture uses real local steps and never contacts GCS."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_3d3v_champion_signoff as signoff  # noqa: E402
from problems.cft_hempt import CFTHemptMDOProblem  # noqa: E402


def test_cic_bulk_subtraction_and_particle_support() -> None:
    geom = signoff.ChannelGeometry(0.01, 0.0, 0.03, 0.03, 0.01)
    grid = signoff.Grid2D(geom, 8, 16)
    speed = np.sqrt(3 * signoff.EV_J / signoff.ELECTRON_MASS_KG)
    # Two opposite thermal velocities in a co-moving plasma and a dead outlier.
    parts = {
        "alive": np.array([1, 1, 0]),
        "r": np.full(3, grid.dr_m / 2),
        "z": np.full(3, grid.dz_m / 2),
        "w": np.ones(3),
        "vr": np.array([speed, -speed, 100 * speed]),
        "vt": np.full(3, speed),
        "vz": np.full(3, speed),
    }
    te, n_eff = signoff._cic_temperature(grid, parts)
    assert np.count_nonzero(n_eff) == 4
    np.testing.assert_allclose(n_eff[:2, :2], 2)
    np.testing.assert_allclose(te[:2, :2], 1)
    assert np.all(te[n_eff == 0] == 0)


def test_quick_capture_matches_unchanged_signoff(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(signoff.wp, "is_cuda_available", lambda: False)
    monkeypatch.setattr(signoff, "_upload_gcs", lambda *_: pytest.fail("Unexpected GCS call"))
    params = json.dumps(CFTHemptMDOProblem().nominal)
    argv = [
        "signoff", "--quick", "--design-id", "nominal", "--params-json", params,
        "--out-dir", str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", argv + ["--capture-ecdi"])
    assert signoff.main() == 0
    report = json.loads((tmp_path / "nominal_3d3v.json").read_text())
    artifact = tmp_path / report["ecdi_samples"]["name"]
    assert report["ecdi_samples"]["sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        signoff.main()
    with np.load(artifact, allow_pickle=False) as f:
        meta = json.loads(str(f["metadata_json"]))
        assert meta["schema"] == "graphic.3d3v.ecdi_proxy.v1"
        assert meta["quick"] and not meta["eligible_for_resolved_fit"]
        assert meta["prescribed_alpha"] == 0 and meta["params"] == json.loads(params)
        np.testing.assert_array_equal(f["field_step"], [1, 2, 3])
        np.testing.assert_allclose(f["field_time_s"], f["field_step"] * meta["solver"]["dt_s"])
        assert f["mach"].shape == (3, 13, 25)
        mask = f["active"]
        assert mask.any() and not mask.all()
        assert np.all(f["effective_particles"][mask] > 0)
        ne = f["ne_m3"]
        cfg = meta["closure"]
        b = np.hypot(f["b_r_t"], f["b_z_t"])
        cs = np.sqrt(signoff.EV_J * np.maximum(f["te_ev"], 0.5) / signoff.XENON_MASS_KG)
        np.testing.assert_allclose(f["mach"], f["e_perp_v_m"] / np.maximum(b, cfg["min_b_t"]) / cs)
        rate_ratio = f["nu_base_s"] / np.maximum(
            b * signoff.ELEMENTARY_CHARGE_C / signoff.ELECTRON_MASS_KG, 1.0
        )
        np.testing.assert_allclose(f["alpha_base_unclipped"], rate_ratio)
        np.testing.assert_allclose(
            f["alpha_analytic"][mask], np.clip(rate_ratio[mask], cfg["alpha_min"], cfg["alpha_max"])
        )
        denom = np.maximum(ne * np.maximum(f["e_perp_v_m"], 100), 1e12)
        proxy = np.where(mask, np.minimum(2, np.abs(f["ne_et_corr_v_m4"]) / denom), 0)
        np.testing.assert_allclose(f["alpha_eff_proxy"], proxy)
        weights = np.where(mask, ne * f["volume_m3"], 0)
        np.testing.assert_allclose(f["ne_volume_weight"], weights)
        expected = [report["history"][i]["alpha_eff_mean"] for i in f["field_step"]]
        np.testing.assert_allclose(
            np.sum(proxy * weights, axis=(1, 2)) / weights.sum(axis=(1, 2)), expected, atol=5e-7
        )

    # A second real run with the same seed excludes the optional observer.
    baseline = tmp_path / "baseline"
    monkeypatch.setattr(sys, "argv", argv[:-1] + [str(baseline)])
    assert signoff.main() == 0
    assert not (baseline / artifact.name).exists()
    base_report = json.loads((baseline / "nominal_3d3v.json").read_text())
    assert "ecdi_samples" not in base_report
    assert report["history"] == base_report["history"]
    with np.load(tmp_path / "nominal_3d3v.npz") as a, np.load(baseline / "nominal_3d3v.npz") as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
