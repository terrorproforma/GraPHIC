"""Model-fitting and certificate checks use a manufactured target only."""

import json
import numpy as np
import pytest

from modern.scripts import export_ecdi_training, fit_ecdi_correction as fitting
from cft_revival.pic2d.ecdi_closure import LocalECDIConfig, compute_local_ecdi_alpha_cpu
from cft_revival.pic2d.models import EV_J, XENON_MASS_KG


def test_quantized_control_matches_runtime_and_relu():
    rows, held = fitting.control()
    model = fitting.fit(rows, held)
    assert model["ticks"] == [1024, 1385, 1024, 663, 1024]
    assert model["test"]["cases"] == 31
    assert model["test"]["candidate_ratio_rmse"] == pytest.approx(0.04217715210519)
    # Use unclipped nodes to distinguish a correct rate from a coincident clamp.
    mach = np.array([r["mach"] for r in rows])
    k = np.asarray(model["mach_correction"])
    u = 4 * mach / (mach + 300)
    slopes = np.diff(k)
    weights = np.diff(slopes, prepend=0)
    expected = k[0] + np.maximum(u[:, None] - np.arange(4), 0) @ weights
    zeros = np.zeros_like(mach)
    b = np.full_like(mach, 0.02)
    e = mach * b * np.sqrt(5 * EV_J / XENON_MASS_KG)
    diag = {}
    cfg = LocalECDIConfig(enabled=True, mach_correction=k.tolist(), alpha_min=0.0)
    actual = compute_local_ecdi_alpha_cpu(
        np.full_like(mach, 2e17), e, zeros, zeros, b, config=cfg, t_e_ev=5, diagnostics=diag
    )
    assert np.all((actual > 0) & (actual < cfg.alpha_max))
    np.testing.assert_allclose(actual / diag["alpha_base_unclipped"], expected, atol=1e-15, rtol=0)
    assert "(1385 : Rat) / 1024" in fitting.certificate(model)
    model["mach_correction"][1] += 0.01
    with pytest.raises(ValueError, match="inconsistent"):
        fitting.certificate(model)


def test_holdout_has_no_training_influence():
    rows, held = fitting.control()
    before = fitting.fit(rows, held)
    changed = [dict(r, nu_resolved_s=50) if r["case_id"] in held else r for r in rows]
    after = fitting.fit(changed + [changed[0]], held)
    assert before["ticks"] == after["ticks"]
    assert before["test"]["candidate_ratio_rmse"] < after["test"]["candidate_ratio_rmse"]
    assert after["train"]["cases"] == 32
    with pytest.raises(ValueError, match="strict subset"):
        fitting.fit(rows, {"missing"})
    with pytest.raises(ValueError, match="cannot identify"):
        fitting.fit([dict(r, mach=2) for r in rows], held)
    with pytest.raises(ValueError, match="positive"):
        fitting.fit([dict(rows[0], nu_resolved_s=float("nan")), *rows[1:]], held)


def test_duplicate_or_modified_records_rejected(tmp_path, monkeypatch):
    path = tmp_path / "rows.jsonl"
    row = {"case_id": "one", "provenance": {"source_sha256": "a" * 64}}
    monkeypatch.setattr(export_ecdi_training, "row_from_evidence", lambda p: row)
    path.write_text(json.dumps(row))
    assert fitting.load_resolved([path]) == [row]
    with pytest.raises(ValueError, match="Duplicate"):
        fitting.load_resolved([path, path])
    path.write_text(json.dumps(dict(row, case_id="different")))
    with pytest.raises(ValueError, match="signed evidence"):
        fitting.load_resolved([path])
