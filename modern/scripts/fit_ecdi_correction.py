"""Fit a bounded four-hinge ReLU correction and check its dyadic weights in Lean.

Run from a checkout. The manufactured control is always labelled and never
produces a deployable settings file. No run is started and no default changes.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import lsq_linear

MODERN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODERN))
sys.path.insert(0, str(MODERN / "src"))
from cft_revival.pic2d.ecdi_closure import LocalECDIConfig, MACH_CORRECTION_SCALE

DEN = 1024
KNOTS = np.linspace(0, 1, 5)


def load_resolved(paths: list[Path]) -> list[dict]:
    """Reproduce each rate from its signed histories before accepting the row."""
    if __package__:
        from .export_ecdi_training import row_from_evidence
    else:
        from export_ecdi_training import row_from_evidence

    rows = []
    seen = set()
    for path in paths:
        row = json.loads(path.read_text())
        evidence = row_from_evidence(path.with_name("evidence.json"))
        if row != evidence:
            raise ValueError(f"{path}: row does not match signed evidence")
        digest = evidence["provenance"]["source_sha256"]
        if digest in seen:
            raise ValueError("Duplicate ECDI evidence")
        seen.add(digest)
        rows.append(evidence)
    return sorted(rows, key=lambda row: row["provenance"]["source_sha256"])


def control():
    """Exact manufactured target. Odd nodes train, even nodes test interpolation."""
    rows = []
    held_out = set()
    for i in range(1, 64):
        x = i / 64
        case = f"control-{i:02d}"
        rows.append(
            dict(
                case_id=case,
                mach=300 * x / (1 - x),
                nu_base_s=1.0,
                nu_resolved_s=1 + 3 * x * (1 - x) * (1 - 2 * x),
            )
        )
        if i % 2 == 0:
            held_out.add(case)
    return rows, held_out


def fit(rows: list[dict], held_out: set[str]) -> dict:
    """Equal weight per operating point. Repeated seeds never cross the split."""
    counts = Counter(row["case_id"] for row in rows)
    if not held_out or not held_out < counts.keys():
        raise ValueError("Specify a nonempty strict subset of case IDs for held-out evaluation")
    test = np.array([r["case_id"] in held_out for r in rows])
    w = np.array([1 / counts[r["case_id"]] for r in rows])
    values = np.array(
        [[r[k] for k in ("mach", "nu_base_s", "nu_resolved_s")] for r in rows], dtype=float
    )
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Mach, baseline and resolved rates must be finite and positive")
    mach, base, observed = values.T
    ratio = observed / base
    if not np.isfinite(ratio).all():
        raise ValueError("Nonfinite target ratio")
    x = mach / (mach + MACH_CORRECTION_SCALE)
    # Hat functions on [0,1]. Endpoints fixed at one, fit only the three deviations.
    X = np.maximum(1 - 4 * np.abs(x[:, None] - KNOTS[1:-1]), 0)
    A = X[~test] * np.sqrt(w[~test, None])
    if np.linalg.matrix_rank(A) < 3:
        raise ValueError("Training cases cannot identify all three interior knots")
    result = lsq_linear(A, (ratio[~test] - 1) * np.sqrt(w[~test]), bounds=(-0.5, 0.5))
    if not result.success:
        raise ValueError(result.message)
    ticks = np.rint(np.r_[1, 1 + result.x, 1] * DEN).astype(int).tolist()
    k = np.array(ticks) / DEN
    LocalECDIConfig(mach_correction=k.tolist())
    prediction = np.interp(x, KNOTS, k)

    def scores(mask):
        def rmse(err):
            return math.sqrt(np.average(err[mask] ** 2, weights=w[mask]))

        return dict(
            rows=int(mask.sum()),
            cases=len({r["case_id"] for r, take in zip(rows, mask) if take}),
            baseline_ratio_rmse=rmse(1 - ratio),
            candidate_ratio_rmse=rmse(prediction - ratio),
            baseline_rate_rmse_s=rmse(base - observed),
            candidate_rate_rmse_s=rmse(base * prediction - observed),
        )

    return dict(
        mach_scale=MACH_CORRECTION_SCALE,
        denominator=DEN,
        ticks=ticks,
        mach_correction=k.tolist(),
        held_out=sorted(held_out),
        train=scores(~test),
        test=scores(test),
        condition_number=float(np.linalg.cond(A)),
    )


def certificate(model: dict) -> str:
    ticks = model["ticks"]
    if (
        model["denominator"] != DEN
        or model["mach_scale"] != 300
        or len(ticks) != 5
        or not all(type(t) is int for t in ticks)
        or [t / DEN for t in ticks] != model["mach_correction"]
    ):
        raise ValueError("Invalid or inconsistent dyadic weight metadata")
    vals = ", ".join(f"({t} : Rat) / {DEN}" for t in ticks)
    return f"""import GraPHICFormal.ECDICorrection
open GraPHICFormal.ECDICorrection
namespace Candidate
def weights : Knots := ⟨{vals}⟩
theorem valid : Valid weights := by decide +kernel
theorem rate (M ν : Rat) (hm : 0 ≤ M) (hn : 0 ≤ ν) :
    ν * (1 / 2) ≤ correctedRate weights M ν ∧ correctedRate weights M ν ≤ ν * (3 / 2) :=
  corrected_rate_bounds weights valid M ν hm hn
#print axioms rate
end Candidate
"""


def check_lean(source: str):
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(Path.home() / ".elan" / "bin"), env.get("PATH", "")])
    opts = dict(cwd=MODERN / "formal", env=env, check=True, text=True)
    subprocess.run(["lake", "build", "GraPHICFormal.ECDICorrection"], **opts)
    subprocess.run(["lake", "env", "lean", "--stdin"], input=source, **opts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--control", action="store_true", help="Manufactured arithmetic check only")
    mode.add_argument("--rows", nargs="+", type=Path, help="Screened exporter JSONL files")
    p.add_argument("--hold-out", nargs="+", metavar="CASE_ID")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--check", action="store_true", help="Verify existing outputs without writing")
    args = p.parse_args()
    if args.control:
        if args.hold_out:
            p.error("The manufactured split is fixed")
        rows, held_out = control()
    else:
        if not args.hold_out:
            p.error("Provide a prospective --hold-out split by operating point")
        rows, held_out = load_resolved(args.rows), set(args.hold_out)
    model = fit(rows, held_out)
    model["source"] = "manufactured_control" if args.control else "resolved_box_estimates"
    model["rows_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    source = certificate(model)
    outputs = {
        "Candidate.lean": source,
        "fit.json": json.dumps(model, allow_nan=False, indent=2, sort_keys=True) + "\n",
    }
    if args.check:
        saved = json.loads((args.out_dir / "fit.json").read_text())
        # BLAS/LAPACK versions can differ in the last bits of reported metrics.
        for key in ("train", "test"):
            for field, value in model[key].items():
                if not math.isclose(value, saved[key][field], rel_tol=1e-10, abs_tol=1e-13):
                    raise ValueError(f"Stale {key} metric: {field}")
            del saved[key], model[key]
        if not math.isclose(
            saved.pop("condition_number"), model.pop("condition_number"), rel_tol=1e-10
        ):
            raise ValueError("Stale condition number")
        if saved != model or (args.out_dir / "Candidate.lean").read_text() != source:
            raise ValueError("Stale data, model or proof")
    check_lean(source)
    if not args.check:
        args.out_dir.mkdir(parents=True, exist_ok=False)
        for name, content in outputs.items():
            (args.out_dir / name).write_text(content, encoding="utf-8")
    print(f"{model['source']}: Lean-checked rate bounds; no settings deployed.")


if __name__ == "__main__":
    main()
