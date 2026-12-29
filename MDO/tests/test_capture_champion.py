"""Regression tests for the campaign movie observer."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from capture_champion import CFTHempt27DMDOProblem, capture


def plan():
    params = dict(CFTHempt27DMDOProblem().nominal, _study_target_us=15.0, _study_chunk_us=0.5)
    return {
        "campaign_id": "test",
        "problem": "cft_hempt_27d",
        "fidelity": "tier1",
        "designs": [{"design_id": "fixture", "params": params, "seed": 91005}],
    }


def test_quick_capture_includes_seed_and_final_state(tmp_path):
    campaign = plan()
    capture(campaign, "fixture", tmp_path, quick=True, device="cpu")
    assert campaign["designs"][0]["params"]["_study_target_us"] == 15.0
    with np.load(tmp_path / "fixture_quick_movie.npz") as f:
        assert str(f["design_id"]) == "fixture"
        assert int(f["seed"]) == 91005
        np.testing.assert_array_equal(f["steps"], [0, 250])
        np.testing.assert_allclose(f["steps"] * f["dt_s"] * 1.0e6, f["t_us"])
        for key in ("n_e_m3", "n_i_m3", "phi_v"):
            assert f[key].shape == (2, 33, 49)
            assert np.isfinite(f[key]).all()
        assert f["n_i_m3"][0].max() > 0
        assert not np.array_equal(*f["n_i_m3"])
        assert not f["n_i_m3"][:, ~f["plasma_mask"]].any()
    result = json.loads((tmp_path / "fixture_quick.json").read_text())
    trial = CFTHempt27DMDOProblem()
    reference = trial.evaluate("fixture", trial.nominal, fidelity="quick", seed=91005, device="cpu")
    assert reference.status == result["status"] == "ok"
    assert result["objectives"] == reference.objectives
    assert result["constraints"] == reference.constraints
    assert result["diagnostics"] == reference.diagnostics


def test_refuse_unaligned_samples_and_full_cpu_runs(tmp_path):
    with pytest.raises(ValueError, match="positive multiple"):
        capture(plan(), "fixture", tmp_path, stride=2001, device="cpu")
    with pytest.raises(ValueError, match="quick"):
        capture(plan(), "fixture", tmp_path, device="cpu")
