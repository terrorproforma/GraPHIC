"""Real smoke run plus manufactured diagnostic controls for the ECDI exporter."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from math import sqrt
from types import SimpleNamespace

import numpy as np
import pytest

from cft_revival.pic2d import anomalous_2d_theta as theta
from cft_revival.pic2d.ecdi_closure import (
    LocalECDIConfig,
    compute_local_ecdi_alpha_cpu,
)
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EV_J,
    XENON_MASS_KG,
)
from modern.scripts import export_ecdi_training as exporter


def test_real_quick_run_is_never_training_data(tmp_path):
    args = ["--device", "cpu", "--quick", "--out-dir", str(tmp_path)]
    assert exporter.main(args) == 0
    source = tmp_path / "evidence.json"
    data = json.loads(source.read_bytes())
    force = np.array(data["mean_friction_y_n_per_m3"])
    assert len(force) == 12
    assert np.isfinite(force).all() and np.any(force != 0)
    assert force[6:].mean() == pytest.approx(np.mean(data["tail_friction_profile_n_per_m3"]))
    assert data["rejected"] == ["quick run"]
    assert not (tmp_path / "rows.jsonl").exists()
    with pytest.raises(ValueError, match="quick"):
        exporter.row_from_evidence(source)
    with pytest.raises(SystemExit):
        exporter.main(args)


def _control(sign=1.0, seed=7):
    """Fabricated histories only in test temp dirs. No solver run or scientific claim."""
    cfg = theta.ECDIConfig(
        lz_m=5e-4,
        ly_m=8e-3,
        nz=8,
        ny=256,
        dt_s=5e-12,
        steps=64000,
        diagnostic_interval=25,
        initial_density_per_m3=2e17,
        electron_temperature_ev=5.0,
        ion_temperature_ev=0.1,
        b_r_t=0.02,
        applied_ez_v_per_m=sign * 35000.0,
        saturation_tail_fraction=0.5,
        seed=seed,
    )
    n = cfg.steps // cfg.diagnostic_interval
    v_y = cfg.applied_ez_v_per_m / cfg.b_r_t
    drag = -ELECTRON_MASS_KG * cfg.initial_density_per_m3 * v_y * 2.5e6
    # Alternating force changes sign but yields the imposed net drag.
    return SimpleNamespace(
        config=cfg,
        backend="warp-cuda",
        time_s=np.arange(1, n + 1) * cfg.diagnostic_interval * cfg.dt_s,
        mean_vy_e_m_per_s=np.full(n, v_y),
        mean_friction_y_n_per_m3=drag * np.tile([-1.0, 3.0], n // 2),
        friction_force_n_per_m3=np.full(cfg.nz, drag),
        rms_ey_v_per_m=np.r_[np.full(n // 2, 2500.0), np.full(n // 2, 12500.0)],
        dominant_ky_per_m=2 * np.pi * 3 / cfg.ly_m,
    )


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_nominal_row_signed_drag_units_and_analytic_parity(tmp_path, sign):
    result = _control(sign)
    cfg = result.config
    assert exporter.export_result(result, tmp_path) == []
    source = tmp_path / "evidence.json"
    row = json.loads((tmp_path / "rows.jsonl").read_bytes())
    assert exporter.row_from_evidence(source) == row
    assert row["provenance"]["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert row["nu_resolved_s"] == pytest.approx(2.5e6)
    assert row["mach"] == pytest.approx(1.75e6 / sqrt(5 * EV_J / XENON_MASS_KG))
    alpha = compute_local_ecdi_alpha_cpu(
        np.array([cfg.initial_density_per_m3]),
        np.zeros(1),
        np.array([cfg.applied_ez_v_per_m]),
        np.array([cfg.b_r_t]),
        np.zeros(1),
        config=LocalECDIConfig(enabled=True, reference_te_ev=cfg.electron_temperature_ev),
    )
    assert row["nu_base_s"] == pytest.approx(
        alpha[0] * cfg.b_r_t * ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG
    )
    # A repeat seed must stay within the same split.
    other = tmp_path / "repeat"
    assert exporter.export_result(_control(sign, seed=8), other) == []
    assert exporter.row_from_evidence(other / "evidence.json")["case_id"] == row["case_id"]


@pytest.mark.parametrize(
    "problem", ["anti_drag", "growing", "wrong_band", "drift", "coarse", "startup"]
)
def test_unsupported_estimates_do_not_export(tmp_path, problem):
    result = _control()
    if problem == "anti_drag":
        result.mean_friction_y_n_per_m3 *= -1
        result.friction_force_n_per_m3 *= -1
    if problem == "growing":
        result.rms_ey_v_per_m[-640:] *= 3
    if problem == "wrong_band":
        result.dominant_ky_per_m *= 10
    if problem == "drift":
        result.mean_vy_e_m_per_s *= -1
    if problem == "coarse":
        result.config = replace(result.config, ny=16)
    if problem == "startup":
        result.config = replace(result.config, steps=100)
    assert exporter.export_result(result, tmp_path)
    assert (tmp_path / "evidence.json").is_file()
    assert not (tmp_path / "rows.jsonl").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"b_r_t": (0.02, 0.01)},
        {"b_r_t": -0.02},
        {"periodic_z": False},
        {"electron_neutral_nu_per_s": 1.0},
        {"ion_mass_kg": 1e-26},
        {"ion_feels_external_ez": True},
        {"initial_density_per_m3": 1e10},
        {"applied_ez_v_per_m": float("nan")},
    ],
)
def test_incompatible_physics_rejected(change):
    with pytest.raises(ValueError):
        exporter._parameters(replace(_control().config, **change))


def test_replay_checks_diagnostics_and_code_fingerprints(tmp_path):
    exporter.export_result(_control(), tmp_path)
    source = tmp_path / "evidence.json"
    original = source.read_bytes()
    for key, value in (("solver_sha256", "0" * 64), ("mean_vy_e_m_per_s", [])):
        source.write_text(json.dumps({**json.loads(original), key: value}))
        with pytest.raises(ValueError):
            exporter.row_from_evidence(source)
    data = json.loads(original)
    expected = data["measurements"]["nu_resolved_s"]
    data["measurements"]["nu_resolved_s"] = np.nextafter(expected, np.inf)
    source.write_text(json.dumps(data))
    replayed = exporter.row_from_evidence(source)
    assert replayed["nu_resolved_s"] == data["measurements"]["nu_resolved_s"]
    data["measurements"]["nu_resolved_s"] *= 2
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="disagree"):
        exporter.row_from_evidence(source)
