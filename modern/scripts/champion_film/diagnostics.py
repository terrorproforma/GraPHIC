"""Frame-for-frame review copy, including the full-grid potential extrema."""

import csv

import numpy as np
from layout import (
    ASH,
    BG,
    COPPER,
    DENSITY,
    FPS,
    ICE,
    INK,
    LINE,
    VOLT,
    H,
    W,
    label,
    mark,
    plane,
    rule,
    text,
)
from PIL import Image, ImageDraw

CHAPTER = 18
PANEL = 526
X0, X1 = 707, 1826
Y0, Y1 = 774, 967


class Samples:
    def __init__(self, design, folder):
        self.d = d = design
        with np.load(folder / f"{d.name}_movie.npz") as f:
            self.ni, self.ne, self.phi = (f[k] for k in ("n_i_m3", "n_e_m3", "phi_v"))
            self.r, self.z, self.steps = f["r_m"] * 1000, f["z_m"] * 1000, f["steps"]
        if (
            self.ne.shape != self.ni.shape
            or not np.isfinite(self.ne).all()
            or np.any(self.ne < 0)
            or np.any(self.ne[:, ~d.mask])
            or np.any(self.ni[:, ~d.mask])
        ):
            raise ValueError("Invalid particle density")
        if len(d.times) > CHAPTER * FPS:
            raise ValueError("Chapter is too short for this sample stride")
        self.low, self.high = self.phi.min((1, 2)), self.phi.max((1, 2))
        self.limits = (-(0.5 * d.voltage + 250.0), max(1800.0, 2.2 * d.voltage + 400.0))
        self.flags = (self.low < self.limits[0]) | (self.high > self.limits[1])
        if not np.array_equal(d.times[self.flags], d.excursions):
            raise ValueError("Inconsistent potential flags")
        self.amin = min(-1500, 500 * np.floor(self.low.min() / 500))
        self.amax = max(2500, 500 * np.ceil(self.high.max() / 500))
        self.base = self.template()

    def xy(self, i, v):
        return (
            round(X0 + (X1 - X0) * self.d.times[i] / 15),
            round(Y0 + (Y1 - Y0) * (self.amax - v) / (self.amax - self.amin)),
        )

    def template(self):
        d = self.d
        im = Image.new("RGB", (W, H), BG)
        mark(im, 86, 82, 1.0, ICE)
        text(im, 146, 97, f"Design {d.key}", 51, "Semibold")
        label(im, 463, 94, f"{d.voltage:.0f} V    /    XENON    /    97 × 129 NODES", ASH, 23)
        rule(im, 86, 129, 1834, 129)
        for i, title in enumerate(("Ion density", "Electron density", "Electric potential")):
            x = 97 + 600 * i
            text(im, x, 191, title, 39, "Medium")
            label(im, x + PANEL, 190, "log₁₀(n / m⁻³)" if i < 2 else "V", ASH, 24, anchor="rs")
            bar = Image.fromarray((DENSITY if i < 2 else VOLT)[None, :, :]).resize((PANEL, 9))
            im.paste(bar, (x, 647))
            for u, value in enumerate(
                ("≤14", "16", "18", "20", "≥22") if i < 2 else ("≤0", "200", "400", "600", "≥800")
            ):
                label(
                    im,
                    x + u * PANEL / 4,
                    690,
                    value,
                    ASH,
                    23,
                    anchor=["ls", "ms", "ms", "ms", "rs"][u],
                )
        rule(im, 86, 728, 1834, 728)
        text(im, 89, 804, "Potential across the grid", 40, "Medium")
        label(im, 92, 921, f"LIMITS   {self.limits[0]:.0f} to {self.limits[1]:.0f} V", COPPER, 23)
        label(im, 92, 1014, "GraPHIC    /    PIC–MCC RERUN", ASH, 22)
        for v in [self.amin, 0, self.amax]:
            y = self.xy(0, v)[1]
            rule(im, X0, y, X1, y, LINE, 1)
            label(im, X0 - 19, y + 7, f"{v:.0f} V", ASH, 20, anchor="rs")
        for v in self.limits:
            y = self.xy(0, v)[1]
            for x in range(X0, X1, 15):
                rule(im, x, y, x + 8, y, COPPER, 2)
        for t in range(0, 16, 3):
            x = X0 + (X1 - X0) * t / 15
            label(im, x, 1014, f"{t} µs", ASH, 21, anchor="ms")
        for values in (self.low, self.high):
            points = [self.xy(i, v) for i, v in enumerate(values)]
            ImageDraw.Draw(im).line(points, LINE, width=2)
        return im

    def frame(self, index):
        d = self.d
        i = min(index, len(d.times) - 1)
        im = self.base.copy()
        label(im, 1457, 94, f"SAMPLE  {i + 1:03d} / {len(d.times)}", ASH, 23, anchor="rs")
        text(im, 1830, 99, f"{d.times[i]:07.4f} µs", 48, "mono", ICE, anchor="rs")
        for j, v in enumerate((self.ni[i], self.ne[i], self.phi[i])):
            u = (np.log10(np.maximum(v, 1e14)) - 14) / 8 if j < 2 else v / 800
            p = plane(d, u, DENSITY if j < 2 else VOLT, (PANEL, 413), native=True)
            im.paste(p, (97 + 600 * j + (PANEL - p.width) // 2, 213 + (413 - p.height) // 2))
        c = COPPER if self.flags[i] else ICE
        label(im, 92, 868, f"{self.low[i]:.1f} to {self.high[i]:.1f} V", c, 33)
        draw = ImageDraw.Draw(im)
        x = self.xy(i, 0)[0]
        rule(im, x, Y0, x, Y1, ASH, 1)
        for a in [self.low, self.high]:
            # The past is blue. The recorded remainder stays muted.
            points = [self.xy(j, v) for j, v in enumerate(a[: i + 1])]
            if i:
                draw.line(points, ICE, width=3)
            x, y = points[-1]
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), INK)
            for j in np.flatnonzero(self.flags):
                if self.limits[0] <= a[j] <= self.limits[1]:
                    continue
                x, y = self.xy(j, a[j])
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), COPPER)
        return im

    def records(self, chapter):
        for i, a in enumerate(self.phi):
            r0, z0 = np.unravel_index(a.argmin(), a.shape)
            r1, z1 = np.unravel_index(a.argmax(), a.shape)
            yield {
                "design": self.d.name,
                "video_frame_zero_based": chapter * CHAPTER * FPS + i,
                "sample": i + 1,
                "step": self.steps[i],
                "time_us": round(self.d.times[i], 8),
                "min_v": self.low[i],
                "min_r_mm": self.r[r0],
                "min_z_mm": self.z[z0],
                "max_v": self.high[i],
                "max_r_mm": self.r[r1],
                "max_z_mm": self.z[z1],
                "lower_limit_v": self.limits[0],
                "upper_limit_v": self.limits[1],
                "outside_limits": int(self.flags[i]),
            }


def review(encode, designs, folder, dst):
    chapters = [Samples(d, folder) for d in designs]

    def frame(t):
        chapter, i = divmod(round(t * FPS), CHAPTER * FPS)
        return chapters[chapter].frame(i)

    encode(dst / "GraPHIC_Field_Review.mp4", CHAPTER * len(chapters), frame)
    rows = [r for j, c in enumerate(chapters) for r in c.records(j)]
    with (dst / "Potential_samples.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
