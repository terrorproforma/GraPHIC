"""Camera rig and validated inputs for the GraPHIC champion film."""

from __future__ import annotations

import ctypes as C
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageFilter
from scipy.ndimage import distance_transform_edt, gaussian_filter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "out" / "champions"
SOURCE = ROOT / "out" / "cft_hempt_cleanv2_v3_prospective_32"
sys.path.insert(0, str(ROOT / "MDO"))
from problems.cft_hempt import resolve_cft_hempt_layout


def visible_nodes(layout, mask):
    """Node centres inside the actual bore or the open plume.

    A cut cell can have nonzero plasma volume with its centre in ceramic.
    Never let the density divided by that tiny volume bleed into the bore
    during smoothing. The shader clips each ray to the continuous profile.
    """
    z, r = np.array(layout.wall_profile_rz_m).T
    axial = z[-1] * np.arange(129) / 68
    radial = np.arange(97)[:, None] * 0.0005
    return mask & ((np.arange(129) >= 68) | (radial <= np.interp(axial, z, r)))


def volume_density(ni, visible):
    """Normalize the display kernel over visible nodes, preserving both endpoints."""
    spatial = (0.74, 0.58)
    weights = gaussian_filter(visible.astype(np.float32), spatial)
    data = np.where(visible, ni, 0)
    filtered = gaussian_filter(data, (0.68, *spatial))
    filtered[[0, -1]] = gaussian_filter(data[[0, -1]], (0, *spatial))
    np.divide(filtered, weights, where=weights > 0, out=filtered)
    return np.log10(np.maximum(1e10, filtered))


def check_trajectory(steps, times, extrema, trace):
    """Catch a swapped result file even if both runs used the same design."""
    sample = {int(s): i for i, s in enumerate(steps)}
    if not trace or trace[-1]["step"] != steps[-1]:
        raise ValueError("Incomplete trajectory")
    last = 0
    for row in trace:
        step = row["step"]
        expected = step * times[-1] / steps[-1]
        if step <= last or abs(row["t_us"] - expected) > 0.0001:
            raise ValueError("Bad trajectory time")
        last = step
        if step in sample:
            # JSON stores hundredths of a volt and the NPZ uses float32.
            actual = [row["phi_min_v"], row["phi_max_v"]]
            if not np.allclose(actual, extrema[sample[step]], rtol=0, atol=0.0055):
                raise ValueError(f"Potential does not match trajectory at step {step}")


class Design:
    def __init__(self, key, capture_dir=None, source=SOURCE):
        self.key = key
        self.name = f"cv2_v3p_{key}"
        rec = json.loads((source / "results" / f"{self.name}.json").read_text())
        plan = json.loads((source / "plan.json").read_text())
        (entry,) = [d for d in plan["designs"] if d["design_id"] == self.name]
        if (
            rec["status"] != "ok"
            or rec["fidelity"] != "tier1"
            or rec["problem"] != "cft_hempt_27d"
            or rec["design_id"] != self.name
            or rec["params"] != entry["params"]
        ):
            raise ValueError(f"Result does not match campaign for {self.name}")
        self.rec = rec
        self.voltage = rec["params"]["v_anode_v"]
        layout = resolve_cft_hempt_layout(
            rec["params"], radial_cells=96, channel_axial_cells=68, plume_axial_cells=60
        )
        self.layout = layout
        self.params = c = np.zeros(128, np.float32)
        c[20:24], c[24:28] = np.array(layout.wall_profile_rz_m).T * 1000
        c[28:32] = [
            layout.wall_thickness_m * 1000,
            layout.housing_outer_radius_m * 1000,
            len(layout.magnet_rings),
            self.voltage,
        ]
        for i, ring in enumerate(layout.magnet_rings):
            c[32 + i * 8 : 38 + i * 8] = [
                1000 * ring[f"{k}_m"]
                for k in ("z_a", "z_b", "r_in_a", "r_in_b", "r_out_a", "r_out_b")
            ]
        with np.load(source / "episodes" / rec["episode_file"]) as ep:
            if not np.allclose(ep["global_params"][0], self.voltage) or not np.allclose(
                ep["target_objectives"][0], rec["objectives"]["thrust_mn"]
            ):
                raise ValueError("Mismatched episode")
            self.mask = ep["plasma_mask"][0].astype(bool)
            visible = visible_nodes(self.layout, self.mask)
            self.averaged = np.ascontiguousarray(
                ep["target_fields"][[2, 0]].transpose(1, 2, 0), dtype=np.float32
            )
            # Supply the nearest interior sample for bilinear texture reads
            # on the ceramic edge. The geometry clips the exterior.
            edge = self.mask & ~visible
            idx = distance_transform_edt(~visible, return_distances=False, return_indices=True)
            self.averaged[edge, 0] = self.averaged[idx[0, edge], idx[1, edge], 0]
        self.movie = None
        self.excursions = np.empty(0)
        self.trace = rec["diagnostics"]["trajectory"]
        if capture_dir:
            with np.load(capture_dir / f"{self.name}_movie.npz") as stream:
                self.times = ts = stream["t_us"]
                steps = stream["steps"]
                total = rec["diagnostics"]["steps"]
                stride = steps[1] if len(steps) > 1 else 0
                if (
                    str(stream["design_id"]) != self.name
                    or stream["seed"] != entry["seed"]
                    or str(stream["campaign_id"]) != plan["campaign_id"]
                    or json.loads(str(stream["params_json"])) != entry["params"]
                    or len(ts) < 100
                    or steps.shape != ts.shape
                    or ts[0] != 0
                    or not np.all(np.diff(ts) > 0)
                    or stride <= 0
                    or stream["total_steps"] != total
                    or not np.array_equal(steps, np.r_[np.arange(0, total, stride), total])
                    or not np.allclose(ts, steps * stream["dt_s"] * 1e6)
                    or not np.allclose(stream["r_m"] * 1000, np.arange(97) * 0.5)
                    or abs(ts[-1] - rec["diagnostics"]["time_us"]) > 0.001
                    or not np.array_equal(stream["plasma_mask"], self.mask)
                    or not np.allclose(stream["z_m"] * 1000, np.arange(129) * c[23] / 68)
                ):
                    raise ValueError(f"Capture failed provenance or grid checks for {key}")
                ni = stream["n_i_m3"]
                phi = stream["phi_v"]
                if phi.shape != ni.shape or not np.isfinite(phi).all():
                    raise ValueError("Invalid potential grid")
                # Evaluate the campaign limits at the higher movie cadence,
                # before any interpolation, display clipping or masking.
                lo = -(0.5 * self.voltage + 250.0)
                hi = max(1800.0, 2.2 * self.voltage + 400.0)
                extrema = np.column_stack((phi.min((1, 2)), phi.max((1, 2))))
                self.excursions = ts[(extrema[:, 0] < lo) | (extrema[:, 1] > hi)]
                # Smooth particle noise before taking logs. Use spatial smoothing
                # alone at the endpoints to preserve the seeded initial state.
                if ni.shape != (len(ts), 97, 129) or not np.isfinite(ni).all() or np.any(ni < 0):
                    raise ValueError("Invalid ion density grid")
                log_ni = volume_density(ni, visible)
                self.movie = np.stack((log_ni, phi), axis=-1)
                self.movie[:, ~self.mask, :] = 0.0
                if not np.isfinite(self.movie).all():
                    raise ValueError("Non-finite data")
            rerun = json.loads((capture_dir / f"{self.name}.json").read_text())
            if (
                rerun["status"] != "ok"
                or rerun["fidelity"] != rec["fidelity"]
                or rerun["problem"] != rec["problem"]
                or rerun["params"] != rec["params"]
                or rerun["design_id"] != self.name
                or rerun["diagnostics"]["steps"] != total
                or rerun["diagnostics"]["dt_ps"] != rec["diagnostics"]["dt_ps"]
            ):
                raise ValueError("Incomplete rerun")
            self.rerun = rerun
            self.trace = rerun["diagnostics"]["trajectory"]
            check_trajectory(steps, ts, extrema, self.trace)

    def fields(self, us=None):
        if us is None:
            return self.averaged
        if self.movie is None:
            raise ValueError("No spatial history was saved in a campaign episode")
        j = np.clip(self.times.searchsorted(us), 1, len(self.times) - 1)
        t = np.float32(
            np.clip((us - self.times[j - 1]) / (self.times[j] - self.times[j - 1]), 0, 1)
        )
        return self.movie[j - 1] * (1 - t) + self.movie[j] * t


class Camera:
    def __init__(self, width, height):
        self.w, self.h = width, height
        OUT.mkdir(exist_ok=True, parents=True)
        lib = OUT / "metal.dylib"
        subprocess.run(
            [
                "clang",
                "-O3",
                "-fobjc-arc",
                "-dynamiclib",
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                str(HERE / "metal_host.m"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        self.gpu = C.CDLL(str(lib))
        self.gpu.setup.argtypes = [C.c_char_p, C.c_int, C.c_int]
        self.gpu.render.restype = C.c_void_p
        self.gpu.render.argtypes = [C.c_void_p, C.c_void_p, C.c_uint, C.c_uint]
        result = self.gpu.setup(bytes(HERE / "thruster.metal"), width, height)
        if result:
            raise RuntimeError(f"Metal setup failed ({result})")

    def shot(
        self,
        design,
        *,
        yaw=25,
        pitch=6,
        roll=-8,
        size=108,
        z=42,
        cut=0,
        distance=230,
        spread=0,
        shell=0,
        energy=1,
        light=1,
        x=0,
        y=0,
        potential=0,
        us=None,
        bloom=0.24,
        width=None,
        height=None,
    ):
        w, h = width or self.w, height or self.h
        if w * h > self.w * self.h:
            raise ValueError("Image exceeds allocated target")
        c = design.params.copy()
        c[:15] = (
            energy,
            size,
            *np.radians([yaw, pitch, roll]),
            z,
            cut,
            distance,
            spread,
            shell,
            light,
            energy,
            x,
            y,
            potential,
        )
        field = design.fields(us)
        if us is not None:
            # The reflected blue on the ceramic follows the near-exit density.
            c[11] *= np.clip((field[:6, 62:69, 0].mean() - 15.0) / 3.6, 0.0, 1.0)
        field = np.ascontiguousarray(field, dtype=np.float32)
        if field.shape != (97, 129, 2):
            raise ValueError("Expected a pair of 97 by 129 fields")
        ptr = self.gpu.render(c.ctypes.data, field.ctypes.data, w, h)
        if not ptr:
            raise RuntimeError("Metal command failed")
        im = Image.frombytes("RGB", (w, h), C.string_at(ptr, w * h * 4), "raw", "RGBX")
        if bloom:
            small = im.resize((w // 6, h // 6), Image.Resampling.BILINEAR)
            glow = small.point([max(0, (i - 96) * bloom * 1.6) for i in range(256)] * 3)
            glow = glow.filter(ImageFilter.GaussianBlur(h / 150)).resize(
                (w, h), Image.Resampling.BILINEAR
            )
            im = ImageChops.screen(im, glow)
        return im
