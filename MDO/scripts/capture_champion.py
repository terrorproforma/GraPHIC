#!/usr/bin/env python3
"""Record time-resolved, axisymmetric PIC fields from a 27D campaign plan.

Use the campaign evaluator itself so time sampling cannot change the seed
density, cathode, timestep, discharge current limits or analysis windows.
The first frame is the seeded initial condition. No diagnostic reset here.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "modern" / "src"))
from cft_revival.pic2d.kernels import deposit_node_moment
from problems.cft_hempt import CFTHempt27DMDOProblem


def density(sim, particles):
    weights = particles.weight_mult
    if weights is None:
        weights = np.ones(particles.count)
    count = deposit_node_moment(sim.masks, particles, weights)
    volume = sim.masks.shape_volume_m3
    return np.divide(
        count * sim.config.macro_weight,
        volume,
        out=np.zeros_like(count),
        where=sim.masks.plasma_node & (volume > 0),
    )


def capture(plan, design_id, output, *, quick=False, device="cuda", stride=4000):
    if plan["problem"] != "cft_hempt_27d" or plan["fidelity"] != "tier1":
        raise ValueError("Expected a tier1 cft_hempt_27d campaign plan")
    if stride <= 0 or stride % 2000:
        raise ValueError("Use a positive multiple of tier1's 2,000-step observation interval")
    if not quick and device == "cpu":
        raise ValueError("Use --quick for CPU tests")
    (design,) = [d for d in plan["designs"] if d["design_id"] == design_id]
    params = dict(design["params"])
    if quick:
        # Study overrides force a production run even when fidelity is quick.
        params.pop("_study_target_us", None)
        params.pop("_study_chunk_us", None)
    output.mkdir(exist_ok=True, parents=True)
    name = design_id + ("_quick" if quick else "")
    meta = {
        "design_id": design_id,
        "seed": design["seed"],
        "params_json": json.dumps(params),
        "campaign_id": plan["campaign_id"],
    }
    frames = []

    def record(sim, step, total):
        if step != total and step % stride:
            return
        s = sim.export_state()
        if s.step != step:
            raise RuntimeError(f"Unsynchronized snapshot {s.step} vs {step}")
        if step == 0:
            grid = sim.masks.grid
            meta.update(
                r_m=grid.r_m,
                z_m=grid.z_m,
                plasma_mask=sim.masks.plasma_node,
                dt_s=sim.config.dt_s,
                total_steps=total,
            )
        fields = np.stack([density(sim, s.electrons), density(sim, s.ions), s.phi_v])
        if not np.isfinite(fields).all():
            raise ValueError(f"Nonfinite fields at {step}")
        frames.append((step, fields.astype(np.float32)))
        if len(frames) % 50 == 1 or step == total:
            print(
                f"{design_id} {step}/{total} ({s.time_s * 1e6:.4f} us), {len(frames)} frames",
                flush=True,
            )

    result = CFTHempt27DMDOProblem().evaluate(
        design_id,
        params,
        seed=design["seed"],
        fidelity="quick" if quick else "tier1",
        device=device,
        observe=record,
    )
    if result.status != "ok":
        raise RuntimeError(result.error)
    steps = np.asarray([step for step, _ in frames])
    if steps[0] != 0 or steps[-1] != meta["total_steps"] or not np.all(np.diff(steps) > 0):
        raise RuntimeError("Invalid capture interval")
    data = np.stack([fields for _, fields in frames])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / (name + "_movie.npz")
        np.savez_compressed(
            path,
            **meta,
            steps=steps,
            t_us=steps * meta["dt_s"] * 1e6,
            n_e_m3=data[:, 0],
            n_i_m3=data[:, 1],
            phi_v=data[:, 2],
        )
        shutil.copyfile(path, output / path.name)
    (output / (name + ".json")).write_text(json.dumps(result.to_ledger_record(), indent=2))
    print("Complete", name, result.objectives, result.constraints, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--design-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--stride", type=int, default=4000)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    capture(
        json.loads(args.plan.read_text()),
        args.design_id,
        args.output,
        quick=args.quick,
        device=args.device,
        stride=args.stride,
    )
