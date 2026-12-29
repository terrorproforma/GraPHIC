"""Illustrative tracers, never a substitute for time-resolved particle data.

Integrate the final PIC grid's radial/axial mean ion velocities with midpoint
RK2. Uniform-area seeding and azimuthal replication visualize fixed-field
flow. Used only in the two explicitly labelled product shots.
"""

import numpy as np
from PIL import Image, ImageChops, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates
from volume import SOURCE


class Tracers:
    dt = 0.0125  # microseconds. 1 km/s = 1 mm/us

    def __init__(self, d, source=SOURCE):
        with np.load(source / "episodes" / d.rec["episode_file"]) as f:
            vr, vz = f["target_fields"][4:6].astype(float)
        norm = gaussian_filter(d.mask.astype(float), 1.2)
        vr, vz = [gaussian_filter(a, 1.2) / np.maximum(norm, 1e-5) for a in (vr, vz)]
        vr[0, :] = 0
        dz = d.params[23] / 68
        end = dz * 128

        def vel(r, z):
            ij = (r * 2, z / dz)
            return [map_coordinates(f, ij, order=1, mode="nearest") for f in (vr, vz)]

        r = np.sqrt((np.arange(512) + 0.5) / 512) * d.params[27] * 0.98
        z = np.full_like(r, d.params[23] + 0.1)
        self.paths = np.empty((1202, len(z), 2), np.float32)
        valid = np.ones_like(z, bool)
        for i in range(len(self.paths)):
            valid &= (r < 48) & (r >= 0) & (z >= d.params[23]) & (z <= end)
            self.paths[i] = np.where(valid[:, None], np.stack((r, z), 1), np.nan)
            if not valid.any():
                self.paths[i:] = np.nan
                break
            dr, dz1 = vel(r, z)
            dr, dz1 = vel(r + 0.5 * self.dt * dr, z + 0.5 * self.dt * dz1)
            r, z = r + self.dt * dr, z + self.dt * dz1
        rng = np.random.default_rng(700 + int(d.key))
        self.indices = rng.integers(0, 512, 9500)
        self.angle = rng.random(len(self.indices)) * 2 * np.pi
        self.phase = rng.uniform(0, 8, len(self.indices))

    def draw(self, cam, image, us, pose, gain=1.0):
        age = np.remainder(us + self.phase, 8.0)
        ix = np.arange(len(age))
        t = (age[ix, None] - np.linspace(0.24, 0, 11)) / self.dt
        lo = np.maximum(t, 0).astype(int)
        frac = t - lo
        idx = self.indices[ix, None]
        rz = (
            self.paths[lo, idx] * (1 - frac[:, :, None])
            + self.paths[lo + 1, idx] * frac[:, :, None]
        )
        rz[t < 0] = np.nan
        r, z = rz.transpose(2, 0, 1)
        x, y = r * np.cos(self.angle[ix, None]), r * np.sin(self.angle[ix, None])
        a, b, g = np.radians([pose[k] for k in ("yaw", "pitch", "roll")])
        z = z - pose["z"]
        right, front = z * np.cos(a) - x * np.sin(a), x * np.cos(a) + z * np.sin(a)
        up, depth = y * np.cos(b) - front * np.sin(b), front * np.cos(b) + y * np.sin(b)
        w, h = image.size
        scale = h * pose["distance"] / (pose["size"] * (pose["distance"] - depth))
        u = w * 0.5 + h * pose["x"] + scale * (np.cos(g) * right - np.sin(g) * up)
        v = h * (0.5 - pose["y"]) - scale * (np.sin(g) * right + np.cos(g) * up)
        pts = np.ascontiguousarray(np.stack((u, v), axis=-1), dtype=np.float32)
        import ctypes as C

        fill = cam.gpu.streaks
        fill.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_int, C.c_int]
        fill.restype = None
        energy = np.zeros((h, w), np.float32)
        fill(energy.ctypes.data, w, h, pts.ctypes.data, len(pts), pts.shape[1] - 1)
        lum = Image.fromarray(np.uint8(255 * (1 - np.exp(-energy * gain))))
        blur = lum.resize((w // 4, h // 4), Image.Resampling.BILINEAR).filter(
            ImageFilter.GaussianBlur(3.5)
        )
        fog = blur.resize((w, h), Image.Resampling.BILINEAR)
        core = Image.merge(
            "RGB", [lum.point([min(255, i * a) for i in range(256)]) for a in (0.72, 1.28, 1.8)]
        )
        halo = Image.merge(
            "RGB", [fog.point([min(255, i * a) for i in range(256)]) for a in (0.18, 1.4, 4.8)]
        )
        return ImageChops.screen(image, ImageChops.screen(core, halo))
