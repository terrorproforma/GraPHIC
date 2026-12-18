"""Reconstruct the six archived 3D3V sign-off summaries without running PIC.

Use the original JSON/NPZ pairs under out/ (or --archive-root). The two extra
*_3d3v_modes reruns of existing designs are deliberately not independent data.
This audit uses only stored late averages. It cannot reconstruct instantaneous
Mach, signed transport, or the trajectory under a different closure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

# Pin the cohort to avoid selecting whichever repeat happens to look best.
COHORT = {
    "cft_hempt_cleanv2_s3_3d3v": ("cv2_16d_s2_084", "cv2_26d_s2_130", "cv2_26d_s2_163"),
    "cft_hempt_cleanv2_v3_prospective_32/signoff_3d3v/results": (
        "cv2_v3p_05",
        "cv2_v3p_06",
        "cv2_v3p_11",
    ),
}
SETTINGS = {
    "nr": 32,
    "nz": 64,
    "max_mode": 4,
    "particles": 128000,
    "steps": 40000,
    "dt_ps": 5.0,
    "sim_time_ns": 200.0,
    "prescribed_alpha": 0.0,
}
FLOOR = 0.008
MULTIPLIER_MAX = 1.5


def _check_mean(value: float, recorded: float, precision: int, name: str) -> None:
    # NPZ stores rounded float32 fields. JSON rounded the float64 reduction.
    if not math.isclose(value, recorded, abs_tol=0.5 * 10**-precision, rel_tol=1e-6):
        raise ValueError(f"{name} disagrees with the archived field reduction")


def _volume_weights(r: np.ndarray, z: np.ndarray) -> np.ndarray:
    # Sign-off uses a full cylindrical mesh. The boundary nodes extend to the
    # domain edges, not half a cell beyond them (mesh.py geometric_volume).
    def edges(axis: np.ndarray) -> np.ndarray:
        if axis[0] != 0 or np.any(np.diff(axis) <= 0):
            raise ValueError("Expected ascending cylindrical coordinates from zero")
        return np.r_[axis[0], (axis[1:] + axis[:-1]) / 2, axis[-1]]

    return np.pi * np.diff(edges(r) ** 2)[:, None] * np.diff(edges(z))[None, :]


def audit_design(folder: Path, design_id: str) -> dict:
    """Cross-check one field pair against its independently stored summary."""
    base = folder / f"{design_id}_3d3v"
    meta_file, field_file = base.with_suffix(".json"), base.with_suffix(".npz")
    meta = json.loads(meta_file.read_text())
    if meta["design_id"] != design_id or any(meta[k] != v for k, v in SETTINGS.items()):
        raise ValueError(f"{design_id}: unexpected sign-off metadata")
    if [row["step"] for row in meta["history"]] != [1, *range(1000, 40001, 1000)]:
        raise ValueError(f"{design_id}: unexpected diagnostic cadence")

    shape = (SETTINGS["nr"] + 1, SETTINGS["nz"] + 1)
    with np.load(field_file, allow_pickle=False) as data:

        def field(key: str, expected: tuple = shape) -> np.ndarray:
            raw = data[key]
            if raw.shape != expected or raw.dtype != np.float32 or not np.isfinite(raw).all():
                raise ValueError(f"{design_id}: invalid {key}")
            return raw.astype(np.float64)

        r, z = field("r_m", (shape[0],)), field("z_m", (shape[1],))
        z_exit = field("z_exit_m", ()).item()
        density, b_mt = field("ne_avg"), field("b_mag_mt")
        effective, baseline = field("alpha_eff_avg"), field("alpha_ecdi_avg")

    if np.any(density < 0) or np.any(b_mt < 0) or not 0 < z_exit <= z[-1]:
        raise ValueError(f"{design_id}: invalid plasma fields or exit position")
    if np.any((effective < 0) | (effective > 2)):
        raise ValueError(f"{design_id}: diagnostic outside archived clip range")
    if not np.all(baseline == float(np.float32(FLOOR))):
        raise ValueError(f"{design_id}: baseline differs from the float32 closure floor")
    _check_mean(float(b_mt.max()), meta["b_peak_mt"], 2, "b_peak_mt")
    _check_mean(z_exit * 1e3, meta["z_exit_mm"], 3, "z_exit_mm")

    # Match run_3d3v_champion_signoff.py: time average FIRST, then apply
    # masks and geometric volume × mean electron density. Its default density
    # gives max(1e-3 * 3e16, 1e14) = 1e14; raw CLI arguments are not archived.
    weights = _volume_weights(r, z) * density
    active = (density >= 1e14) & (b_mt >= max(1.0, 0.01 * b_mt.max()))
    row = {
        "design_id": design_id,
        "json_sha256": hashlib.sha256(meta_file.read_bytes()).hexdigest(),
        "npz_sha256": hashlib.sha256(field_file.read_bytes()).hexdigest(),
    }
    for region, mask in (("global", active), ("exit_cusp", active & (z >= 0.7 * z_exit))):
        if not mask.any():
            raise ValueError(f"{design_id}: empty {region} mask")
        eff, ref = (
            float(np.average(a[mask], weights=weights[mask])) for a in (effective, baseline)
        )
        for key, value, digits in (
            ("late_alpha_eff", eff, 5),
            ("late_alpha_ecdi", ref, 5),
            ("ratio_3d3v_to_ecdi", eff / ref, 3),
        ):
            _check_mean(value, meta[f"{key}_{region}"], digits, f"{design_id}: {key}_{region}")
        row[region] = {
            "active_nodes": int(mask.sum()),
            "alpha_eff": round(eff, 8),
            "alpha_ecdi": round(ref, 8),
            "ratio": round(eff / ref, 5),
        }
    return row


def audit_archive(root: Path) -> dict:
    rows = [audit_design(root / path, name) for path, names in COHORT.items() for name in names]
    if len({row["design_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate design in sign-off cohort")
    # For fixed nonnegative x and k in [0.5,1.5], clamp(k*x) <= 1.5*clamp(x).
    # This survives nonnegative weighted averages. Allow one float32 step for
    # storage of the baseline and round the displayed upper bound outwards.
    upper = MULTIPLIER_MAX * float(np.nextafter(np.float32(FLOOR), np.float32(np.inf)))
    return {
        "schema_version": 1,
        "source": "MDO/scripts/run_3d3v_champion_signoff.py",
        "cohort": COHORT,
        "excluded_repeats": "cft_hempt_cleanv2_s3_3d3v_modes",
        "settings": SETTINGS,
        "diagnostic": (
            "Absolute azimuthal density-field covariance over modes 1 through 4 divided "
            "by max(ne * max(E_perp, 100 V/m), 1e12) in SI, clipped to [0,2], zero if inactive."
        ),
        "reduction": (
            "21 snapshots from 100 to 200 ns inclusive, then weight by cylindrical node volume "
            "times mean density. Use mean density >= 1e14 m^-3 (assumed launch default) and "
            "B >= max(1 mT, 1% of peak). Exit cusp additionally requires z >= 0.7 z_exit."
        ),
        "scope": (
            "Short modal runs. Absolute correlation is not signed mobility. No local Mach or "
            "unclamped rates were saved. The ceiling applies to unchanged inputs and weights only."
        ),
        "baseline_floor_all_nodes_float32": FLOOR,
        "preclamp_multiplier_max": MULTIPLIER_MAX,
        "fixed_input_mean_upper_bound": math.ceil(upper * 1e9) / 1e9,
        "designs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-root", type=Path, default=Path(__file__).resolve().parents[2] / "out"
    )
    parser.add_argument("--output-json", type=Path, help="Print to stdout if omitted")
    args = parser.parse_args()
    report = json.dumps(audit_archive(args.archive_root), indent=2, allow_nan=False)
    if args.output_json:
        if not args.output_json.name.endswith(".json") or args.output_json.name.endswith(
            "_3d3v.json"
        ):
            parser.error("Choose a separate output JSON file, not an archive record")
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()
