"""Plan a prospective homogeneous Xe box study, without launching by default.

Run 'python modern/scripts/plan_ecdi_study.py --root out/ecdi_study' to review
the plan. Add --quick for one CPU smoke test or --device cuda --run-index N
for a single local CUDA job. Use --summary to audit the complete study.
No cloud submission or implicit fallback. A screened fit is exploratory.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

MODERN = Path(__file__).resolve().parents[1]
if __package__:
    from . import export_ecdi_training as export
else:
    sys.path.insert(0, str(MODERN / "src"))
    sys.path.insert(0, str(MODERN / "scripts"))
    import export_ecdi_training as export

# All seeds and refinements for a condition share the same assignment.
TRAIN = (80, 100, 300, 900, 1100)
HELD_OUT = (180, 500)


def plan() -> dict:
    jobs = []
    for i, mach in enumerate(sorted(TRAIN + HELD_OUT)):
        # E_z = M B c_s. Sound speed uses the reference temperature.
        ez = mach * (0.02 * math.sqrt(5 * export.EV_J / export.XENON_MASS_KG))
        for seed in (100 + 2 * i, 101 + 2 * i):
            for kind in ("base", "mesh", "time"):
                space = 2 if kind == "mesh" else 1
                time = 2 if kind == "time" else 1
                cfg = export.solver.ECDIConfig(
                    applied_ez_v_per_m=ez,
                    b_r_t=0.02,
                    initial_density_per_m3=2e17,
                    electron_temperature_ev=5.0,
                    ion_temperature_ev=0.1,
                    seed=seed,
                    particles_per_cell=32,
                    nz=8 * space,
                    ny=512 * space,
                    lz_m=5e-4,
                    ly_m=8e-3,
                    dt_s=5e-12 / time,
                    steps=64000 * time,
                    diagnostic_interval=25 * time,
                    saturation_tail_fraction=0.5,
                )
                if failures := export._resolution(cfg, export._parameters(cfg)):
                    raise ValueError(f"M={mach} {kind}: {failures}")
                jobs.append(
                    {
                        "index": len(jobs),
                        "case_id": export.case_id(cfg),
                        "mach": mach,
                        "split": "train" if mach in TRAIN else "held_out",
                        "variant": kind,
                        "name": f"M{mach}_seed{seed}_{kind}",
                        "config": asdict(cfg),
                        "pairs": cfg.nz * cfg.ny * cfg.particles_per_cell,
                    }
                )
    return {
        "schema": "graphic.ecdi.study.v1",
        "jobs": jobs,
        "total_jobs": len(jobs),
        "total_steps": sum(j["config"]["steps"] for j in jobs),
        "max_pairs": max(j["pairs"] for j in jobs),
        "particle_steps": sum(2 * j["pairs"] * j["config"]["steps"] for j in jobs),
    }


def _verify_rejection(evidence: dict) -> None:
    """Count a rejected box only when its signed histories reproduce the decision."""
    if any(evidence[key] != value for key, value in export._source_hashes().items()):
        raise ValueError("solver, closure or exporter source digest mismatch")
    cfg = export.solver.ECDIConfig(**evidence["config"])
    p = export._parameters(cfg)
    if export._resolution(cfg, p):
        raise ValueError("planned case no longer meets resolution requirements")
    measurements, reasons = export._measure(evidence, cfg, p)
    if not reasons or reasons != evidence["rejected"]:
        raise ValueError("recorded rejection differs from signed diagnostics")
    for key, expected in (("parameters", p), ("measurements", measurements)):
        saved = evidence[key]
        if not isinstance(saved, dict) or saved.keys() != expected.keys():
            raise ValueError(f"incomplete {key}")
        for name, value in expected.items():
            actual = saved[name]
            if value is None:
                if actual is not None:
                    raise ValueError("rejected measurement with an inferred rate")
            elif type(actual) not in (float, int) or not math.isclose(actual, value, rel_tol=1e-12):
                raise ValueError(f"archived {name} disagrees with signed diagnostics")


def inspect_job(root: Path, job: dict) -> dict:
    folder = root / job["name"]
    path = folder / "evidence.json"
    rows = folder / "rows.jsonl"
    if not path.exists() and not rows.exists():
        return {"status": "missing"}
    try:
        evidence = json.loads(path.read_text())
        if evidence["config"] != job["config"] or evidence["backend"] != "warp-cuda":
            raise ValueError("unexpected settings or backend")
        if evidence["quick"] is not False:
            raise ValueError("quick result in production folder")
        if evidence["rejected"]:
            if rows.exists():
                raise ValueError("rejected run with an exported row")
            _verify_rejection(evidence)
            return {"status": "rejected", "reasons": evidence["rejected"]}
        row = export.row_from_evidence(path)
        if row["case_id"] != job["case_id"] or json.loads(rows.read_text()) != row:
            raise ValueError("row differs from recomputed evidence")
        return {"status": "accepted", "nu_resolved_s": row["nu_resolved_s"]}
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
        return {"status": "invalid", "reason": str(exc)}


def summarize(root: Path, study: dict) -> dict:
    records = [{"name": j["name"], **inspect_job(root, j)} for j in study["jobs"]]
    counts = Counter(r["status"] for r in records)
    report = {"counts": dict(counts), "records": records, "fit_command": None}
    # Never silently drop a rejected box, a replicate or an inconvenient refinement.
    if counts["accepted"] != len(records):
        return report
    rates = {r["name"]: r["nu_resolved_s"] for r in records}
    base = [j for j in study["jobs"] if j["variant"] == "base"]
    # Report sensitivities separately. Refinements are paired checks, never training labels.
    changes = {}
    for j in base:
        name = j["name"].removesuffix("_base")
        changes[name] = {v: rates[f"{name}_{v}"] / rates[j["name"]] - 1 for v in ("mesh", "time")}
    report["relative_changes_from_base"] = changes
    spread = {}
    for case in sorted({j["case_id"] for j in base}):
        a, b = [rates[j["name"]] for j in base if j["case_id"] == case]
        spread[case] = abs(a - b) / (0.5 * (a + b))
    report["relative_seed_spread"] = spread
    report["scope"] = "Review seed and refinement sensitivity before fitting. No convergence claim."
    report["fit_command"] = shlex.join(
        [
            "python",
            "modern/scripts/fit_ecdi_correction.py",
            "--rows",
            *(str(root / j["name"] / "rows.jsonl") for j in base),
            "--hold-out",
            *sorted({j["case_id"] for j in base if j["split"] == "held_out"}),
            "--out-dir",
            str(root / "candidate"),
        ]
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--root", type=Path, default=Path("out/ecdi_study"))
    parser.add_argument("--device", choices=("cuda",))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--run-index", type=int)
    mode.add_argument("--summary", action="store_true")
    args = parser.parse_args(argv)
    if bool(args.device) != (args.run_index is not None):
        parser.error("supply both --device cuda and --run-index N for a local GPU run")
    if args.quick:
        return export.main(["--quick", "--device", "cpu", "--out-dir", str(args.root / "smoke")])
    study = plan()
    if args.run_index is None:
        output = summarize(args.root, study) if args.summary else study
        print(json.dumps(output, indent=2, allow_nan=False))
        return 0
    if not 0 <= args.run_index < study["total_jobs"]:
        parser.error(f"run index must be in [0, {study['total_jobs'] - 1}]")
    job = study["jobs"][args.run_index]
    folder = args.root / job["name"]
    if folder.exists():
        parser.error(f"refusing to overwrite {folder}")
    cfg = export.solver.ECDIConfig(**job["config"])
    print(f"{job['name']} on local CUDA, {cfg.steps} steps, {job['pairs']} pairs", flush=True)
    result = export.solver.run_ecdi_2d_theta(cfg, backend="cuda")
    reasons = export.export_result(result, folder)
    print(folder, reasons or "accepted")
    return 1 if reasons else 0


if __name__ == "__main__":
    raise SystemExit(main())
