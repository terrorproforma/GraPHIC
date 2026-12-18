r"""Collect one homogeneous periodic z–θ ECDI box for a transport fit.

Start with --quick --device cpu --out-dir out/ecdi_smoke. Quick runs save
diagnostics only. Production example (requires CUDA):

    python modern/scripts/export_ecdi_training.py --device cuda \
        --ez-v-m 35000 --b-t 0.02 --te-ev 5 --density-m3 2e17 --seed 7 \
        --out-dir out/ecdi_01

The row describes the *box*, not individual grid points. A periodic box
conserves mean density. Its imposed E_z and uniform B_r are perpendicular.
The reference T_e sets the sound speed, matching the constant-T_e closure
mode. This is not a measurement of the heated electron distribution.
The numerical gates are conservative study choices, not a convergence
proof. Check resolution and replicate across seeds before interpreting fits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from cft_revival.pic2d import anomalous_2d_theta as solver
from cft_revival.pic2d import ecdi_closure
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    XENON_MASS_KG,
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(data: dict[str, Any]) -> bytes:
    return (json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode()


def _source_hashes() -> dict[str, str]:
    return {
        "solver_sha256": _digest(Path(solver.__file__).read_bytes()),
        "closure_sha256": _digest(Path(ecdi_closure.__file__).read_bytes()),
        "exporter_sha256": _digest(Path(__file__).read_bytes()),
    }


def _conditions(cfg: solver.ECDIConfig) -> dict[str, float]:
    return {
        key: float(getattr(cfg, key))
        for key in (
            "applied_ez_v_per_m",
            "b_r_t",
            "initial_density_per_m3",
            "electron_temperature_ev",
            "ion_temperature_ev",
            "ion_mass_kg",
        )
    }


def case_id(cfg: solver.ECDIConfig) -> str:
    """Keep replicates and refinements of the same operating point on one split."""
    return "ecdi-" + _digest(_json(_conditions(cfg)))[:20]


def _parameters(cfg: solver.ECDIConfig) -> dict[str, float]:
    """Recover unclipped nu_0 for the active perpendicular-field branch."""
    base = ecdi_closure.LocalECDIConfig(enabled=True, reference_te_ev=cfg.electron_temperature_ev)
    if not cfg.periodic_z or cfg.ion_feels_external_ez or cfg.electron_neutral_nu_per_s != 0:
        raise ValueError("requires a periodic, collisionless box driven on electrons alone")
    if cfg.ion_mass_kg != XENON_MASS_KG:
        raise ValueError("the Xe reference requires the physical xenon ion mass")
    # The kinetic initializer divides by |B|. A negative B_r would reverse the
    # required drift relative to that initialization.
    if not np.isscalar(cfg.b_r_t) or not math.isfinite(cfg.b_r_t) or cfg.b_r_t < base.min_b_t:
        raise ValueError("requires a uniform positive scalar radial B above the closure floor")
    if cfg.initial_density_per_m3 < base.min_density_per_m3 or cfg.electron_temperature_ev < 0.5:
        raise ValueError("density or reference temperature below closure floor")
    drift = cfg.applied_ez_v_per_m / cfg.b_r_t
    if not math.isfinite(drift) or abs(drift) <= 1e3:
        raise ValueError("invalid or unresolved E/B drift")
    cs = math.sqrt(EV_J * cfg.electron_temperature_ev / cfg.ion_mass_kg)
    # Read the exact unclamped baseline from the closure used in production.
    diagnostics: dict[str, np.ndarray] = {}
    ecdi_closure.compute_local_ecdi_alpha_cpu(
        n_e=np.array([cfg.initial_density_per_m3]),
        e_r=np.zeros(1),
        e_z=np.array([cfg.applied_ez_v_per_m]),
        b_r=np.array([cfg.b_r_t]),
        b_z=np.zeros(1),
        config=base,
        ion_mass_kg=cfg.ion_mass_kg,
        diagnostics=diagnostics,
    )
    if not diagnostics["active"][0]:
        raise ValueError("inactive analytical closure")
    q = ELEMENTARY_CHARGE_C
    density_factor = cfg.initial_density_per_m3 * q**2 / EPSILON_0_F_PER_M
    omega_pi = math.sqrt(density_factor / cfg.ion_mass_kg)
    omega_pe = math.sqrt(density_factor / ELECTRON_MASS_KG)
    omega_ce = q * cfg.b_r_t / ELECTRON_MASS_KG
    return {
        "drift_m_s": drift,
        "mach": float(diagnostics["mach"][0]),
        "nu_base_s": float(diagnostics["nu_base_s"][0]),
        "c_ecdi": base.c_ecdi,
        "mach_saturation": base.mach_saturation,
        "omega_pi_rad_s": omega_pi,
        "omega_pe_rad_s": omega_pe,
        "omega_ce_rad_s": omega_ce,
        "lambda_debye_m": cs / omega_pi,
        "k_res_rad_m": omega_ce / abs(drift),
    }


def _resolution(cfg: solver.ECDIConfig, p: dict[str, float]) -> list[str]:
    """Reject inadequate runs before committing GPU time to them."""
    wavelength = math.tau / p["k_res_rad_m"]
    tail_s = cfg.steps * cfg.dt_s * cfg.saturation_tail_fraction
    if cfg.steps % cfg.diagnostic_interval:
        return ["irregular final diagnostic interval"]
    if cfg.steps // cfg.diagnostic_interval * cfg.saturation_tail_fraction < 32:
        return ["fewer than 32 tail samples"]
    reasons = []
    if tail_s * p["omega_pi_rad_s"] < math.tau:
        reasons.append("tail shorter than one ion plasma period")
    if cfg.diagnostic_interval * cfg.dt_s * p["omega_ce_rad_s"] > math.pi / 2:
        reasons.append("fewer than four diagnostics per cyclotron period")
    if max(p["omega_pe_rad_s"], p["omega_ce_rad_s"]) * cfg.dt_s > 0.5:
        reasons.append("electron timestep too large")
    if max(cfg.dz_m, cfg.dy_m) > 2 * p["lambda_debye_m"] or cfg.particles_per_cell < 16:
        reasons.append("mesh or particle loading underresolved")
    if cfg.ly_m < 2 * wavelength or cfg.dy_m > wavelength / 12:
        reasons.append("azimuthal mesh does not resolve the ECDI resonance")
    return reasons


def _measure(
    evidence: dict[str, Any], cfg: solver.ECDIConfig, p: dict[str, float]
) -> tuple[dict[str, Any], list[str]]:
    vy = np.asarray(evidence["mean_vy_e_m_per_s"], dtype=float)
    force = np.asarray(evidence["mean_friction_y_n_per_m3"], dtype=float)
    rms = np.asarray(evidence["rms_ey_v_per_m"], dtype=float)
    times = np.asarray(evidence["time_s"], dtype=float)
    profile = np.asarray(evidence["tail_friction_profile_n_per_m3"], dtype=float)
    if profile.shape != (cfg.nz,) or not np.isfinite(profile).all():
        raise ValueError("invalid friction profile")
    for a in (times, vy, force, rms):
        if a.shape != (cfg.steps // cfg.diagnostic_interval,) or not np.isfinite(a).all():
            raise ValueError("missing, incomplete or nonfinite signed diagnostic history")
    steps = np.arange(cfg.diagnostic_interval, cfg.steps + 1, cfg.diagnostic_interval)
    if not np.allclose(times, steps * cfg.dt_s, rtol=1e-12, atol=0):
        raise ValueError("diagnostic times inconsistent with input")
    if (rms < 0).any() or not math.isfinite(evidence["dominant_ky_per_m"]):
        raise ValueError("invalid wave diagnostics")
    # Match the zero-based step test in run_ecdi_2d_theta.
    tail = steps - 1 >= int((1.0 - cfg.saturation_tail_fraction) * cfg.steps)
    if tail.sum() < 32 or (~tail).sum() < 8:
        raise ValueError("insufficient pre-tail or tail history")
    if not math.isclose(
        float(force[tail].mean()), float(profile.mean()), rel_tol=1e-9, abs_tol=1e-18
    ):
        raise ValueError("signed force history disagrees with the solver tail")
    reasons: list[str] = []
    drift = p["drift_m_s"]
    rho_e = ELECTRON_MASS_KG * cfg.initial_density_per_m3
    # Average the signed force before dividing. Mean(abs(R_y)) is biased
    # upwards even for zero-mean noise. Each row is one independent box.
    for name, values in (("E_y RMS", rms), ("signed friction", force), ("drift", vy)):
        first, second = (float(w.mean()) for w in np.array_split(values[tail], 2))
        if abs(first - second) > 0.2 * max(abs(first), abs(second)):
            reasons.append(f"unstable {name} across half-tail windows")
    mean_vy = float(vy[tail].mean())
    mean_r = float(force[tail].mean())
    if abs(mean_vy / drift - 1.0) > 0.2 or abs(mean_vy) <= 1e3:
        reasons.append("measured electron drift inconsistent with E/B")
    if mean_r * drift >= 0:
        reasons.append("wave force does not oppose E/B drift")
    if float(rms[tail].mean()) <= 1.5 * float(rms[:8].mean()):
        reasons.append("no sustained wave growth over startup")
    if not 0.5 <= evidence["dominant_ky_per_m"] / p["k_res_rad_m"] <= 3:
        reasons.append("dominant wave outside ECDI band")
    return {
        "tail_samples": int(tail.sum()),
        "mean_vy_m_s": mean_vy,
        "mean_friction_y_n_per_m3": mean_r,
        "nu_resolved_s": -mean_r / (rho_e * mean_vy) if not reasons else None,
    }, reasons


def export_result(result: solver.ECDIResult, out_dir: Path, *, quick: bool = False) -> list[str]:
    """Save replayable diagnostic evidence and emit a row only if screened in."""
    cfg = result.config
    p = _parameters(cfg)
    reasons = ["quick run"] if quick else _resolution(cfg, p)
    if result.mean_friction_y_n_per_m3 is None:
        raise ValueError("signed friction history required")
    evidence = {
        "config": asdict(cfg),
        "backend": result.backend,
        **_source_hashes(),
        "parameters": p,
        "quick": quick,
        "measurements": {},
        "time_s": result.time_s.tolist(),
        "mean_vy_e_m_per_s": result.mean_vy_e_m_per_s.tolist(),
        "mean_friction_y_n_per_m3": result.mean_friction_y_n_per_m3.tolist(),
        "tail_friction_profile_n_per_m3": result.friction_force_n_per_m3.tolist(),
        "rms_ey_v_per_m": result.rms_ey_v_per_m.tolist(),
        "dominant_ky_per_m": result.dominant_ky_per_m,
    }
    if not reasons:
        evidence["measurements"], reasons = _measure(evidence, cfg, p)
    evidence["rejected"] = reasons
    data = _json(evidence)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "rows.jsonl").exists():
        raise FileExistsError("choose a new directory for each run")
    with (out_dir / "evidence.json").open("xb") as f:
        f.write(data)
    if not reasons:
        row = row_from_evidence(out_dir / "evidence.json")
        with (out_dir / "rows.jsonl").open("xb") as f:
            f.write(_json(row))
    return reasons


def row_from_evidence(path: Path) -> dict[str, Any]:
    """Recompute a row and all gates from archived signed solver diagnostics.

    Matching a file digest ties the row to its recorded evidence. It cannot
    independently attest that the source simulation was run as reported.
    """
    data = Path(path).read_bytes()
    try:
        evidence = json.loads(data)
        if evidence["quick"] is not False or evidence["rejected"] != []:
            raise ValueError("quick or rejected ECDI record")
        if evidence["backend"] not in ("cpu", "warp-cuda"):
            raise ValueError("unknown ECDI solver backend")
        if any(evidence[key] != value for key, value in _source_hashes().items()):
            raise ValueError("solver, closure or exporter source digest mismatch")
        cfg = solver.ECDIConfig(**evidence["config"])
        if evidence["config"] != asdict(cfg):
            raise ValueError("incomplete ECDI configuration")
        p = _parameters(cfg)
        if reasons := _resolution(cfg, p):
            raise ValueError(", ".join(reasons))
        measurements, reasons = _measure(evidence, cfg, p)
        if reasons:
            raise ValueError(", ".join(reasons))
        # Different NumPy builds can round reductions differently. Recheck
        # the screening decisions above, allow tiny last-bit differences in
        # scalar reductions, and preserve the original values for the row hash.
        for name, expected in (("parameters", p), ("measurements", measurements)):
            saved = evidence[name]
            if not isinstance(saved, dict) or saved.keys() != expected.keys() or any(
                type(saved[key]) not in (int, float)
                or not math.isclose(saved[key], value, rel_tol=1e-12)
                for key, value in expected.items()
            ):
                raise ValueError("archived rates disagree with resolved diagnostics")
        p = evidence["parameters"]
        measurements = evidence["measurements"]
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("incomplete or invalid ECDI evidence") from exc
    return {
        "case_id": case_id(cfg),
        "mach": p["mach"],
        "nu_base_s": p["nu_base_s"],
        "nu_resolved_s": measurements["nu_resolved_s"],
        "provenance": {
            "kind": "resolved_ecdi",
            "source_sha256": _digest(data),
            "solver_sha256": evidence["solver_sha256"],
            "backend": evidence["backend"],
            "seed": cfg.seed,
            "conditions": _conditions(cfg),
            "temperature_basis": "configured_reference",
            "tail_samples": measurements["tail_samples"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--quick", action="store_true", help="60 steps, diagnostics only")
    parser.add_argument("--ez-v-m", type=float, default=35000.0)
    parser.add_argument("--b-t", type=float, default=0.02)
    parser.add_argument("--te-ev", type=float, default=5.0)
    parser.add_argument("--density-m3", type=float, default=2e17)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=64000)
    parser.add_argument("--dt-s", type=float, default=5e-12)
    parser.add_argument("--diagnostic-interval", type=int, default=25)
    parser.add_argument("--nz", type=int, default=8)
    parser.add_argument("--ny", type=int, default=256)
    parser.add_argument("--lz-m", type=float, default=5e-4)
    parser.add_argument("--ly-m", type=float, default=8e-3)
    parser.add_argument("--ppc", type=int, default=32)
    args = parser.parse_args(argv)
    if any((args.out_dir / name).exists() for name in ("rows.jsonl", "evidence.json")):
        parser.error("choose a new output directory for each run")
    cfg = solver.ECDIConfig(
        periodic_z=True,
        applied_ez_v_per_m=args.ez_v_m,
        b_r_t=args.b_t,
        electron_temperature_ev=args.te_ev,
        initial_density_per_m3=args.density_m3,
        ion_temperature_ev=0.1,
        seed=args.seed,
        steps=args.steps,
        dt_s=args.dt_s,
        diagnostic_interval=args.diagnostic_interval,
        saturation_tail_fraction=0.5,
        nz=args.nz,
        ny=args.ny,
        lz_m=args.lz_m,
        ly_m=args.ly_m,
        particles_per_cell=args.ppc,
    )
    if args.quick:
        cfg = replace(cfg, steps=60, diagnostic_interval=5, nz=8, ny=32, particles_per_cell=8)
    elif args.device == "cpu" and (
        cfg.steps > 10000 or cfg.nz * cfg.ny * cfg.particles_per_cell > 10**6
    ):
        parser.error("use --quick on CPU or --device cuda for a production run")
    p = _parameters(cfg)
    if not args.quick and (reasons := _resolution(cfg, p)):
        parser.error(", ".join(reasons))
    result = solver.run_ecdi_2d_theta(cfg, backend=args.device)
    reasons = export_result(result, args.out_dir, quick=args.quick)
    print("Diagnostics saved to", args.out_dir / "evidence.json")
    if reasons:
        print("No training row:", ", ".join(reasons))
        return 0 if args.quick else 1
    print("Screened row saved to", args.out_dir / "rows.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
