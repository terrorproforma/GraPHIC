"""Motion graphics for From particles to propulsion. Dimensions are in HD pixels."""

import json
from functools import cached_property, lru_cache

import numpy as np
from diagnostics import Samples
from documentary import BASE
from film import ORDER, Film
from layout import (
    ASH,
    BG,
    COPPER,
    DENSITY,
    ICE,
    INK,
    LINE,
    VOLT,
    H,
    W,
    ease,
    face,
    fade,
    label,
    mark,
    mix,
    out,
    plane,
    rule,
    sat,
    shade,
    text,
)
from PIL import Image, ImageDraw, ImageFilter
from volume import OUT, ROOT, SOURCE, resolve_cft_hempt_layout

FIG = ROOT / "modern/paper/figures"
SEA = (109, 227, 190)
MUTE = (106, 128, 154)
PALE = (207, 222, 232)
INKBLUE = (18, 32, 52)
GRID = (36, 50, 71)
DARK = (13, 20, 31)


def page():
    return Image.new("RGB", (W, H), BG)


def fit(im, x, y, words, size, width, style="Semibold", color=INK, a=1, anchor="ls"):
    while face(size, style).getlength(words) > width:
        size -= 1
    text(im, x, y, words, size, style, color, a, anchor)


def heading(im, tag, title, sub=None):
    label(im, 89, 202, tag, COPPER, 25)
    fit(im, 80, 313, title, 92, 1760)
    if sub:
        text(im, 88, 386, sub, 37, "Regular", ASH)


def side(im, tag, lines, sub, accent=ICE):
    label(im, 90, 315, tag, accent, 27)
    for j, s in enumerate(lines):
        fit(im, 78, 467 + 106 * j, s, 105, 815)
    for j, s in enumerate(sub):
        fit(im, 89, 515 + 106 * (len(lines) - 1) + 43 + j * 55, s, 39, 786, "Regular", PALE)


def foot(im, title, extra=""):
    label(im, 88, 1007, title, ASH, 23)
    if extra:
        label(im, 1833, 1007, extra, ICE, 23, anchor="rs")


def dot(im, x, y, r, col):
    ImageDraw.Draw(im).ellipse((x - r, y - r, x + r, y + r), col)


def arrow(im, x1, y1, x2, y2, col=ASH, w=3, size=15):
    a = np.arctan2(y2 - y1, x2 - x1)
    rule(im, x1, y1, x2, y2, col, w)
    for r in (-0.57, 0.57):
        rule(im, x2, y2, x2 - size * np.cos(a + r), y2 - size * np.sin(a + r), col, w)


def bars(im, rows, p, *, x=546, y=440, w=995, dy=94, mx=None, colors=None):
    mx = mx or max(row[1] for row in rows)
    for j, (s, v, report) in enumerate(rows):
        c = colors[j] if colors else ICE
        b = y + dy * j
        a = out((p - 0.066 * j) / 0.42)
        fit(im, 89, b + 15, s, 43, x - 115, "Medium", INK)
        rule(im, x, b, x + w, b, GRID, 19)
        end = x + w * v / mx * a
        if a > 0:
            rule(im, x, b, end, b, c, 19)
        fit(im, 1830, b + 15, report, 43, 1830 - x - w - 16, "mono", c, a, "rs")


@lru_cache(18)
def img(path):
    return Image.open(path).convert("RGB")


def crop(pic, wh, cx, cy, span):
    w, h = wh
    span = min(span, pic.width, pic.height * w / h)
    hh = span * h / w
    x = max(0, min(pic.width - span, cx - span / 2))
    y = max(0, min(pic.height - hh, cy - hh / 2))
    return pic.resize(wh, Image.Resampling.BILINEAR, box=(x, y, x + span, y + hh))


def glow(im):
    a = im.resize((480, 270)).point([max(0, (x - 65) * 0.65) for x in range(256)] * 3)
    from PIL import ImageChops

    return ImageChops.screen(im, a.filter(ImageFilter.GaussianBlur(3.5)).resize(im.size))


def schematic(im, key, p):
    # A single bilinear shape function, or an illustrative loop. No simulated observables.
    x0, y0, side = 984, 210, 680
    if key == "loop":
        names = ["Deposit charge", "Solve fields", "Move particles", "Sample collisions"]
        points = [(1330, 266), (1610, 548), (1330, 835), (1045, 548)]
        for j, (x, y) in enumerate(points):
            x2, y2 = points[(j + 1) % 4]
            arrow(
                im,
                mix(x, x2, 0.18),
                mix(y, y2, 0.18),
                mix(x, x2, 0.8),
                mix(y, y2, 0.8),
                LINE,
                3,
                21,
            )
            u = (p * 2.0 - j / 4) % 1 * 4
            if u < 1:
                dot(im, mix(x, x2, u), mix(y, y2, u), 10, COPPER)
        for j, (x, y) in enumerate(points):
            c = ICE if int(p * 8) % 4 == j else ASH
            dot(im, x, y, 43, INKBLUE)
            label(im, x, y + 12, str(j + 1).zfill(2), c, 32, anchor="ms")
            text(im, x, y + 94 if j != 0 else y - 72, names[j], 34, "Medium", INK, anchor="ms")
        return im
    n = 4 if key == "deposit" else 12
    dx = side / n
    for j in range(n + 1):
        x = x0 + j * dx
        y = y0 + j * dx
        rule(im, x, y0, x, y0 + side, GRID, 2)
        rule(im, x0, y, x0 + side, y, GRID, 2)
    if key == "deposit":
        for j in range(n + 1):
            for i in range(n + 1):
                dot(im, x0 + dx * j, y0 + dx * i, 4, MUTE)
        px = 1.05 + 1.8 * ease(p)
        py = 1.69 + 0.38 * np.sin(p * 5.9)
        x, y = x0 + px * dx, y0 + py * dx
        i, j = int(px), int(py)
        nodes = [(q, v) for q in (i, i + 1) for v in (j, j + 1)]
        weights = np.array([(1 - abs(px - q)) * (1 - abs(py - v)) for q, v in nodes])
        # Largest-remainder rounding keeps the displayed fractions consistent.
        pct = np.floor(weights * 100).astype(int)
        pct[np.argsort(pct - 100 * weights)[: 100 - pct.sum()]] += 1
        for (q, v), a, numeric in zip(nodes, weights, pct):
            xx, yy = x0 + q * dx, y0 + v * dx
            rule(im, x, y, xx, yy, ICE, 2)
            dot(im, xx, yy, 5 + 43 * np.sqrt(a), ICE)
            label(
                im,
                xx + (-41 if q == i else 41),
                yy + 10,
                f"{numeric}%",
                INK,
                28,
                anchor="rs" if q == i else "ls",
            )
        dot(im, x, y, 17, COPPER)
        text(im, x, y + 8, "+", 23, "Bold", BG, anchor="ms")
        label(im, 1325, 949, "TOTAL CHARGE    /    100%", ICE, 23, anchor="ms")
    elif key == "push":
        for i in range(1, n):
            for j in range(1, n):
                x, y = x0 + dx * i, y0 + dx * j
                arrow(im, x - 12, y, x + 12, y, LINE, 2, 6)
        # Illustrative constant-acceleration update, positions proportional to t^2.
        for i in range(5):
            for j in range(6):
                u = (p * 1.65 + j / 6 + 0.09 * i) % 1
                x = x0 + side * (0.04 + 0.92 * u**2)
                y = y0 + (i + 1) * side / 6
                rule(im, x - 68 * u + 2, y, x, y, (65, 124, 173), 4)
                dot(im, x, y, 8, ICE)
        label(im, 1325, 948, "POSITIVE IONS    /    UNIFORM FIELD", ICE, 23, anchor="ms")
    else:
        for j in range(7):
            u = (j * 0.131 + p * 1.2) % 1
            x = x0 + u * side
            y = y0 + side * 0.5 + 126 * np.sin(u * 9 + 0.13 * j) * np.cos(j * 1.75) + 38 * (j - 3)
            dot(im, x, y, 6, ICE)
        for sign, c in ((-1, COPPER), (1, ICE)):
            y = y0 + side * (0.5 + sign * 0.32)
            arrow(im, x0 + 60, y, x0 + 620, y, c, 4, 21)
            px = x0 + 60 + 560 * ease((p * 1.5) % 1)
            dot(im, px, y, 14, c)
            label(im, x0 + 340, y - 40, ("PARTICLES" if sign < 0 else "FIELD"), c, 28, anchor="ms")
        label(im, 1325, 565, "ENERGY EXCHANGE", INK, 32, anchor="ms")
    return glow(im)


def flow(im, things, p, x=92, y=555, w=1732):
    dx = w / len(things)
    for j, (name, info) in enumerate(things):
        xx = x + dx * (j + 0.5)
        c = COPPER if j == len(things) - 1 else ICE
        if j:
            rule(im, xx - dx + 42, y, xx - 42, y, LINE, 3)
            u = (2 * p - j / len(things)) % 1
            rule(im, xx - dx + 42, y, mix(xx - dx + 42, xx - 42, u), y, c, 3)
            dot(im, mix(xx - dx + 42, xx - 42, u), y, 6, c)
        dot(im, xx, y, 42, INKBLUE)
        label(im, xx, y + 10, f"{j + 1:02d}", c, 29, anchor="ms")
        fit(im, xx, y + 124, name, 44, dx - 14, "Medium", INK, anchor="ms")
        fit(im, xx, y + 180, info, 32, dx - 8, "Regular", ASH, anchor="ms")


class Studio(Film):
    def __init__(self):
        super().__init__(OUT / "captures")

    @cached_property
    def powis(self):
        docs = []
        for n, title in [
            ("1x_v100", "1 × V100"),
            ("4x_v100", "4 × V100"),
            ("1x_a100", "1 × A100"),
            ("1x_h100mega", "1 × H100 Mega"),
            ("8x_h100mega", "8 × H100 Mega"),
        ]:
            r = json.loads(
                (ROOT / "out/powis2025_all_gpus" / f"powis2025_{n}_500us.json").read_text()
            )
            assert r["total_steps"] == 12500000
            docs.append((title, r))
        return docs

    @cached_property
    def spokes(self):
        with Image.open(FIG / "powis2025_spoke_animation.gif") as gif:
            frames = []
            for i in range(gif.n_frames):
                gif.seek(i)
                frames.append(
                    gif.convert("RGB")
                    .crop((81, 62, 396, 377))
                    .resize((728, 728), Image.Resampling.BICUBIC)
                )
            return frames

    @cached_property
    def data(self):
        rows = json.loads(
            (ROOT / "out/cft_hempt_cleanv2_s4a_clean_labels/relabel_summary.json").read_text()
        )["episodes"]
        assert len(rows) == 1926
        arr = np.array(
            [(r["new_thrust_mn"], r["new_theta_90_deg"], r["new_eta_pct"]) for r in rows]
        )
        return arr[np.random.default_rng(818).permutation(len(arr))]

    @cached_property
    def review(self):
        return Samples(self.ds["11"], OUT / "captures")

    def hero(self, key, p, tag, lines, sub, kind="flow"):
        d = self.ds[key]
        bo = kind == "bore"
        im = self.cam.shot(
            d,
            yaw=24 + ease(p) * 22 if bo else 27 - 19 * ease(p),
            pitch=5 + 4 * p,
            roll=15 * p - 9,
            z=31 if bo else 48,
            x=0.402,
            y=0.006,
            size=125 - 15 * ease(p),
            distance=260,
            cut=39 * (1 - ease(p * 1.5)) if bo else 0,
            energy=0 if bo else 0.9,
            spread=12 * (1 - ease((p - 0.12) * 1.3)) if bo else 0,
            light=0.68,
        )
        shade(im, (0, 0, 978, H), 560, 978, 0.98)
        side(im, tag, lines, sub)
        return im

    def make(self, s, t, p):
        key = s["id"]
        d = self.ds["05"]
        dur = s["frames"] / 24
        a = max(0, t - s["cues"][0]["at"])

        def cue(i):
            return s["cues"][i]["at"]

        im = page()
        if key == "opening":
            if t < cue(2):
                im = self.cam.shot(
                    d,
                    yaw=8 + 22 * p,
                    pitch=5,
                    roll=-9 + 6 * p,
                    z=39,
                    size=67 + 59 * out(p),
                    x=0.12,
                    y=0,
                    cut=0,
                    us=p * 20,
                    light=0.66,
                )
                shade(im, (0, 796, W, 284), 230, 0, 0.88, 1)
                label(
                    im,
                    88,
                    977,
                    "XENON    /    SIMULATED ION DENSITY    /    DESIGN 05",
                    ICE,
                    26,
                    out(t / 0.55),
                )
                return fade(im, ease(t / 0.56))
            u = (t - cue(2)) / (dur - cue(2))
            pose = {
                "yaw": 38 - 19 * u,
                "pitch": 9,
                "roll": 10 - 6 * u,
                "z": 38,
                "x": -0.105,
                "y": 0.03,
                "distance": 230,
                "size": 99 + 12 * u,
            }
            im = self.streamlines("05", a * 1.3, pose, 0.7, light=0.69, cut=47, energy=0.11)
            arrow(im, 800, 912, 424, 912, INK, 4, 20)
            arrow(im, 1100, 912, 1476, 912, ICE, 4, 20)
            label(im, 436, 977, "THRUST", INK, 28)
            label(im, 1470, 977, "ION FLOW TRACERS", ICE, 28, anchor="rs")
            return im
        if key == "stakes":
            im = self.hero(
                "05",
                p,
                "THE DESIGN PROBLEM",
                ["Thrust", "or lifetime?"],
                ["Impacts can remove material", "from the ceramic wall."],
            )
            foot(im, "CUTAWAY    /    AVERAGED ION DENSITY")
        elif key == "title":
            u = ease(p)
            im = self.cam.shot(
                d,
                yaw=70 - 51 * u,
                roll=-19 + 31 * u,
                pitch=8,
                z=27,
                distance=235,
                size=106,
                x=0.41,
                spread=13 * (1 - u),
                cut=46 * (1 - u),
                energy=0,
                light=0.66,
            )
            shade(im, (0, 0, 1140, H), 510, 1140, 0.98)
            mark(im, 101, 320, 1.42, COPPER)
            label(im, 193, 329, "ELECTRIC PROPULSION", INK, 30)
            text(im, 79, 572, "GraPHIC", 202, "Bold")
            text(im, 91, 701, "From particles to propulsion", 61, "Medium")
            label(im, 96, 964, "GRAPH-CAPTURED PLASMA HYBRID-IMPLICIT CODE", ASH, 25)
        elif key == "route":
            im = self.hero(
                "05",
                p,
                "CASE STUDY    /    401 V",
                ["Design 05"],
                ["What the AI predicts.", "What the simulation finds."],
            )
            foot(im, "STAGE 4A    /    CUSPED-FIELD XENON THRUSTER")
        elif key in ("loop", "deposit", "push", "energy"):
            info = {
                "loop": (
                    "PARTICLE IN CELL",
                    ["One step", "at a time."],
                    ["A numerical particle represents", "many physical particles."],
                ),
                "deposit": (
                    "DEPOSIT",
                    ["Sharing", "charge."],
                    ["The weights change with position.", "Their sum stays constant."],
                ),
                "push": (
                    "FIELD SOLVE    /    PUSH",
                    ["Fields move", "particles."],
                    ["Monte Carlo collisions sample", "scattering and ionization."],
                ),
                "energy": (
                    "SEMI-IMPLICIT    /    ECSIM",
                    ["Balancing", "energy."],
                    ["A coupled update reduces", "artificial grid heating."],
                ),
            }
            im = schematic(im, key, p)
            side(im, *info[key])
            foot(
                im,
                "BILINEAR WEIGHTING    /    ILLUSTRATION"
                if key == "deposit"
                else "METHOD    /    SCHEMATIC",
            )
        elif key == "scale":
            us = d.times[-1] * p
            im = self.cam.shot(
                d,
                us=us,
                size=126,
                x=0.37,
                z=51,
                y=0.004,
                cut=0,
                yaw=9 + 11 * p,
                pitch=5,
                light=0.65,
            )
            shade(im, (0, 0, 950, H), 500, 950, 0.99)
            side(
                im,
                "DESIGN 05    /    8 ps PER STEP",
                [f"{round(1874000 * p):,}", "steps"],
                [f"{us:06.3f} µs of plasma time"],
            )
            foot(im, "RECORDED STARTUP    /    ION DENSITY", "1,874,000 STEPS")
        elif key == "energytest":
            heading(
                im,
                "ENERGY CONSERVATION    /    100,000 STEPS",
                "Can a coarse grid stay cold?",
                "Cell width = 30 Debye lengths     /     Closed numerical test",
            )
            labels = ["Explicit CIC", "Explicit TSC", "Lewis EC + TSC", "Exact ECsim-MG"]
            vals = [7.52e4, 2.92e4, 2.67e-3, 2.60e-12]
            for i, (name, v, fmt) in enumerate(
                zip(labels, vals, ["75,200", "29,200", "0.00267", "2.60 × 10⁻¹²"])
            ):
                y = 513 + i * 100
                text(im, 90, y + 12, name, 39, "Medium")
                xx = 532 + (np.log10(v) + 13) * 55
                rule(im, 532, y, 1522, y, GRID, 2)
                x = 532 + (xx - 532) * out((p - 0.05 * i) / 0.32)
                c = (COPPER, COPPER, ASH, ICE)[i]
                rule(im, 532, y, x, y, c, 6)
                dot(im, x, y, 12, c)
                text(im, 1830, y + 13, fmt, 36, "mono", c, anchor="rs")
            for v, word in [(-13, "10⁻¹³"), (-7, "10⁻⁷"), (-1, "10⁻¹"), (5, "10⁵")]:
                label(im, 532 + 55 * (v + 13), 903, word, MUTE, 25, anchor="ms")
            foot(im, "MAXIMUM RELATIVE ENERGY ERROR    /    LOG SCALE", "LOWER IS BETTER")
        elif key == "constants":
            im = self.cam.shot(
                d,
                us=2 + 12 * p,
                size=110,
                x=0.375,
                z=61,
                y=0.01,
                cut=0,
                yaw=10 + 23 * ease(p),
                pitch=7,
                roll=4,
                light=0.65,
            )
            shade(im, (0, 0, 957, H), 507, 954, 0.99)
            side(
                im,
                "XENON    /    UNSCALED PIC",
                ["Physical", "constants"],
                ["Xenon ion mass", "Vacuum permittivity"],
            )
            foot(im, "DESIGN 05    /    RECORDED ION DENSITY")
        elif key == "graph":
            heading(
                im,
                "CUDA GRAPH CAPTURE",
                "Record once. Replay the step.",
                "The host launches a sequence of GPU operations as one graph.",
            )
            flow(
                im,
                [
                    ("Deposit", "Charge"),
                    ("Solve", "Electric field"),
                    ("Push", "Velocity"),
                    ("Collide", "Interactions"),
                    ("Record", "Diagnostics"),
                ],
                p,
            )
            for j in range(25):
                rule(im, 157 + j * 67, 860, 193 + j * 67, 860, ICE if j < 25 * p else GRID, 11)
            foot(im, "GPU EXECUTION    /    SCHEMATIC", "REPEATED TIMESTEPS")
        elif key == "fusion":
            heading(im, "MULTIGRID    /    KERNEL FUSION", "Less data to move.")
            for i, n in enumerate([32, 16, 8, 4]):
                x = 100 + i * 223
                y = 510 + 49 * i
                w = 337 - i * 49
                c = ICE if int(8 * p) % 4 == i else MUTE
                for j in range(n + 1):
                    rule(im, x + j * w / n, y, x + j * w / n, y + w, c, 1 if i < 2 else 2)
                    rule(im, x, y + j * w / n, x + w, y + j * w / n, c, 1 if i < 2 else 2)
            text(im, 1087, 515, "One fused pass", 55, "Semibold")
            for j, cap in enumerate(["Move particles", "Sample collisions", "Deposit moments"]):
                label(im, 1092, 620 + j * 79, f"0{j + 1}", COPPER, 27)
                text(im, 1163, 624 + j * 79, cap, 42, "Medium", INK, out((p - j * 0.12) / 0.42))
            foot(im, "FIELD SOLVER    /    FINE TO COARSE", "PARTICLE OPERATIONS    /    SCHEMATIC")
        elif key == "ladder":
            heading(
                im,
                "H100    /    STEPS PER SECOND",
                "Where the speed came from",
                "Same benchmark family, with different solver options enabled",
            )
            bars(
                im,
                [
                    ("ECsim baseline", 49.3, "49.3"),
                    ("CUDA graph", 135.6, "135.6"),
                    ("GPU multigrid", 335.1, "335.1"),
                    ("Fused, extended physics", 450.6, "450.6"),
                ],
                p,
                x=665,
                w=865,
                y=501,
                dy=113,
                colors=[MUTE, ASH, ICE, COPPER],
            )
            foot(
                im,
                "1.50–1.67 MILLION PARTICLES    /    51 × 205 GRID",
                "L1    /    L2    /    L3    /    L9",
            )
        else:
            return self.experiments(s, t, p)
        return im

    @cached_property
    def twins(self):
        records = []
        for k in ["163", "130", "061", "167"]:
            a = f"cv2_26d_s2_{k}.json"
            r = [
                json.loads((ROOT / "out" / path).read_text())
                for path in [
                    "cft_hempt_cleanv2_champ_ab_twins_4/results/cots_twin_" + a,
                    "cft_hempt_cleanv2_26d_w1_192/results/" + a,
                ]
            ]
            records.append(r)
        return records

    def experiments(self, s, t, p):
        key = s["id"]
        im = page()
        if key == "turner":
            heading(
                im,
                "TURNER ET AL.    /    2013",
                "Helium discharge",
                "Center ion density relative to the benchmark",
            )
            x, y = 1050, 452
            for j in range(-4, 5):
                xx = x + 135 * j
                rule(im, xx, y, xx, y + 388, LINE if j != 0 else ASH, 1 if j else 3)
                label(im, xx, 891, str(j) + "%", ASH, 25, anchor="ms")
            for j, (cond, err) in enumerate([("30 mTorr", -0.40), ("100 mTorr", -0.82)]):
                yy = y + 100 + j * 177
                text(im, 87, yy + 15, cond, 48, "Medium")
                rule(im, x - 405, yy, x + 405, yy, (31, 72, 85), 45)
                u = out((p - 0.16 * j) / 0.57)
                dot(im, x + 135 * err * u, yy, 19, ICE)
                label(im, 1820, yy + 16, f"{err:.2f}%", ICE, 42, u, anchor="rs")
            foot(im, "MIDPLANE DENSITY    /    REFERENCE AT ZERO", "±3% REFERENCE BAND")
        elif key in ("spoke", "powis"):
            flipped = key == "powis"
            q = min(1, p * 1.04)
            frame = self.spokes[round((len(self.spokes) - 1) * q)]
            im.paste(frame, (1009, 189))
            rule(im, 1008, 188, 1737, 188, LINE, 1)
            if flipped:
                side(
                    im,
                    "POWIS ET AL.    /    2025",
                    ["12,500,000", "steps"],
                    ["256 × 256 cells    /    40 ps per step", "500 µs of simulated time"],
                )
                for j in range(0, 729, 23):
                    rule(im, 1009 + j, 189, 1009 + j, 917, (32, 45, 66), 1)
                    rule(im, 1009, 189 + j, 1737, 189 + j, (32, 45, 66), 1)
                foot(
                    im,
                    "TILED EXPLICIT SOLVER    /    COARSE GRID OVERLAY",
                    "REPLAY    /    RTX 5090",
                )
            else:
                side(
                    im,
                    "PENNING DISCHARGE    /    HELIUM",
                    ["A rotating", "spoke."],
                    ["Each pass raises the ion density", "at the fixed probe."],
                )
                x = 1009 + 728 * 0.75
                y = 189 + 364
                ImageDraw.Draw(im).ellipse((x - 15, y - 15, x + 15, y + 15), outline=INK, width=3)
                rule(im, x + 15, y, x + 102, y, INK, 2)
                label(im, x + 103, y - 20, "PROBE", INK, 22, anchor="rs")
                foot(
                    im,
                    "RECORDED ION DENSITY    /    5 × 5 cm DOMAIN",
                    "RTX 5090    /    SLOW MOTION",
                )
        elif key == "hardware":
            heading(im, "COMPLETED RUNS    /    WALL TIME", "Same grid. Same 500 microseconds.")
            rows = [
                (name, r["summary"]["elapsed_s"] / 60, f"{r['summary']['elapsed_s'] / 60:.2f} min")
                for name, r in self.powis
            ]
            bars(im, rows, p, x=580, y=428, dy=103, w=932, colors=[ASH, ASH, ICE, ICE, COPPER])
            foot(im, "POWIS 2025    /    COLLISIONLESS PENNING TEST", "MEASURED    /    MINUTES")
        elif key == "agreement":
            heading(im, "CROSS-CHECK    /    SAME FIVE RUNS", "Does the plasma agree?")
            colors = [COPPER, SEA, ICE, (224, 178, 255), INK]
            x = 173
            y = 842
            w = 999
            h = 390
            for i in range(4):
                yy = y - h * i / 3
                rule(im, x, yy, x + w, yy, GRID, 2)
                label(im, x - 23, yy + 9, str(i * 2), ASH, 24, anchor="rs")
            for i in range(6):
                xx = x + w * i / 5
                label(im, xx, 898, str(5 * i), ASH, 24, anchor="ms")
            label(im, x, 401, "ION DENSITY    /    10¹⁵ m⁻³", ICE, 25)
            label(im, 1290, 401, "SPOKE FREQUENCY", ASH, 25)
            for j, (name, r) in enumerate(self.powis):
                c = colors[j]
                prof = r["half_profiles"]
                pts = [
                    (x + w * z / 0.025, y - h * d / 6.0e15)
                    for z, d in zip(prof["x_m"], prof["ni_m3"])
                ]
                progress = ease((p - j * 0.074) / 0.56)
                pts = pts[: 1 + round((len(pts) - 1) * progress)]
                if len(pts) > 1:
                    ImageDraw.Draw(im).line(pts, c, 3)
                    dot(im, *pts[-1], 5, c)
                yy = 493 + 80 * j
                label(im, 1290, yy, name, c, 25, anchor="ls")
                label(
                    im,
                    1828,
                    yy,
                    f"{r['summary']['f_spoke_khz']:.2f} kHz",
                    c,
                    26,
                    out(progress),
                    anchor="rs",
                )
            foot(im, "DISTANCE FROM THE CENTER    /    mm", "42.16–43.92 kHz")
        elif key in ("hall", "optics", "nozzle"):
            is_spray = key == "nozzle" and t >= s["cues"][1]["at"]
            prefix, tag, words, sub, low = {
                "hall": (
                    "spt100",
                    "SPT-100    /    HALL THRUSTER",
                    ["16.36 km/s"],
                    ["Simulated peak ion speed", "Laser measurement    17.2 km/s"],
                    "−4.9%    /    PEAK AXIAL VELOCITY",
                ),
                "optics": (
                    "g1_git",
                    "NSTAR    /    GRIDDED ION",
                    ["Through", "the grid."],
                    ["40.61 km/s axial ion speed", "Charge exchange drives wear."],
                    "ION OPTICS    /    4 µs RUN",
                ),
                "nozzle": (
                    "m1_",
                    "MAGNETIC NOZZLE",
                    ["Where does", "flow detach?"],
                    ["Expansion along a magnetic field", "Peak Mach number    3.23"],
                    "PLUME DETACHMENT    /    14 µs RUN",
                ),
            }[key]
            if is_spray:
                prefix, tag, words, sub, low = (
                    "e4_",
                    "ELECTROSPRAY    /    ION SOURCE",
                    ["3.1° to 20.2°"],
                    ["95% beam half-angle", "Mesh only → close pairs included"],
                    "HYBRID PARTICLE–PARTICLE / PARTICLE–MESH",
                )
            pic = img(next((FIG / "hero_3d").glob(prefix + "*.png")))
            u = 2 * p % 1 if key == "nozzle" else p
            im = crop(
                pic,
                (W, H),
                pic.width * (0.42 + 0.1 * u),
                pic.height * 0.5,
                pic.width * (0.94 - 0.15 * u),
            )
            shade(im, (0, 0, 1270, H), 300, 1260, 0.99)
            shade(im, (0, 0, W, 237), 94, 237, 0.97, 1)
            shade(im, (0, 839, W, 241), 173, 0, 0.96, 1)
            side(im, tag, words, sub)
            foot(im, low, "SIMULATION RENDER")
        elif key == "bore":
            im = self.hero(
                "05",
                p,
                "CUSPED-FIELD THRUSTER",
                ["Inside", "the channel."],
                ["Ceramic shapes the bore.", "Magnets shape the field."],
                kind="bore",
            )
            foot(im, "DESIGN 05    /    RESOLVED HARDWARE PROFILE", "EXPLODED VIEW")
        elif key == "variables":
            import atlas

            im = atlas.sheet(self.plans, p * 3.9, False)
            step = sum(t >= c["at"] for c in s["cues"][1:])
            items = [
                ("16", "Base design", "Bore, materials and ring sizes"),
                ("26", "Magnet geometry", "Bevels and magnetization angles"),
                ("27", "Operating voltage", "300 to 700 volts"),
            ]
            n, word, detail = items[step]
            label(im, 95, 297, "DESIGN VARIABLES", COPPER, 28)
            text(im, 69, 591, n, 293, "Semibold")
            text(im, 89, 716, word, 68, "Medium")
            text(im, 92, 807, detail, 43, "Regular", PALE)
            foot(im, "LAYOUTS FROM THE 27-VARIABLE SHORTLIST")
        elif key == "wave":
            heading(im, "WAVE ZERO    /    TWO 5,000-DESIGN SWEEPS", "10,000 short simulations")
            u = ease(p * 1.5)
            for j in range(2):
                a = np.arange(5000).reshape(50, 100)
                tile = np.zeros((50, 100, 3), np.uint8)
                tile[:] = GRID
                tile[a < u * 5000] = ICE if not j else COPPER
                b = np.zeros((400, 800, 3), np.uint8)
                b[:] = BG
                for dx in range(5):
                    for dy in range(5):
                        b[dy::8, dx::8] = tile
                x = 102 + 910 * j
                im.paste(Image.fromarray(b), (x, 430))
                label(
                    im,
                    x,
                    900,
                    ["16 INPUTS    /    STEPPED", "26 INPUTS    /    SHAPED"][j],
                    INK,
                    27,
                )
            foot(
                im,
                "ONE MARK PER DESIGN    /    SCHEMATIC DISPATCH ORDER",
                "INDEPENDENT GPU WORKERS",
            )
        elif key == "trade":
            heading(
                im,
                "1,926 LONGER RUNS    /    EACH DOT IS ONE DESIGN",
                "The trade between thrust and spread",
            )
            x = 194
            y = 879
            w = 1540
            h = 464
            for deg in [20, 35, 50, 65, 80]:
                yy = y - h * (80 - deg) / 60
                rule(im, x, yy, x + w, yy, GRID, 2)
                label(im, 146, yy + 8, str(deg) + "°", ASH, 27, anchor="rs")
            # Labels decrease upwards to put the narrowest plumes at the top.
            for v in range(0, 101, 20):
                xx = x + w * v / 100
                label(im, xx, y + 45, str(v), ASH, 25, anchor="ms")
            dr = ImageDraw.Draw(im)
            for thrust, angle, eff in self.data[: max(1, round(out(p * 1.2) * 1926))]:
                xx = x + w * thrust / 100
                yy = y - h * (80 - angle) / 60
                c = COPPER if eff >= 30 else (78, 170, 222)
                dr.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), c)
            label(im, x, 386, "NARROWER PLUME ↑", ASH, 23)
            foot(im, "THRUST    /    mN", "ORANGE    /    ANODE EFFICIENCY ≥ 30%")
        elif key == "twins":
            heading(
                im, "MATCHED CHANNELS    /    STAGE 2 STUDY", "What changed when the magnets did?"
            )
            for j, r in enumerate(self.twins[0]):
                lay = resolve_cft_hempt_layout(
                    r["params"], radial_cells=96, channel_axial_cells=68, plume_axial_cells=60
                )
                x, y = 293 + 884 * j, 608
                k = 7.46
                rule(im, x - 40, y, x + 592, y, LINE)
                dr = ImageDraw.Draw(im)
                for sign in [-1, 1]:
                    a = [
                        (x + k * z * 1000, y + k * sign * v * 1000)
                        for z, v in lay.wall_profile_rz_m
                    ]
                    b = [(xx, yy + sign * lay.wall_thickness_m * k * 1000) for xx, yy in a]
                    dr.polygon(a + b[::-1], (142, 160, 174), INK, 2)
                    for ring in lay.magnet_rings:
                        pts = [
                            (
                                x + k * 1000 * ring[f"z_{ab}_m"],
                                y + k * sign * 1000 * ring[f"r_{io}_{ab}_m"],
                            )
                            for ab, io in [("a", "in"), ("b", "in"), ("b", "out"), ("a", "out")]
                        ]
                        c = [ICE, COPPER][j]
                        dr.polygon(
                            pts, tuple(int(f * (0.17 + 0.24 * ease(p * 1.7))) for f in c), c, 3
                        )
                label(
                    im,
                    x + 213,
                    927,
                    ["STEPPED RINGS", "BEVELED RINGS + TILTED MAGNETIZATION"][j],
                    INK,
                    26,
                    anchor="ms",
                )
            foot(
                im,
                "PAIR 163    /    CROSS-SECTIONS AT EQUAL SCALE",
                "500 V    /    4.24 sccm XENON",
            )
        elif key == "ab":
            heading(
                im, "FOUR MATCHED PAIRS    /    500 V", "The same change had different effects."
            )
            label(im, 86, 396, "ANODE EFFICIENCY", ASH, 26)
            label(im, 1826, 396, "STEPPED   →   SHAPED", ASH, 26, anchor="rs")
            for j, r in enumerate(self.twins):
                y = 488 + 105 * j
                left, right = [x["constraints"]["anode_efficiency_pct"] for x in r]
                u = out((p - j * 0.12) / 0.37)
                label(im, 90, y + 10, "PAIR  " + r[1]["design_id"][-3:], INK, 29)
                rule(im, 345, y, 1345, y, GRID, 3)
                x1 = 345 + 20 * left
                x2 = 345 + 20 * mix(left, right, u)
                rule(im, x1, y, x2, y, ASH, 5)
                dot(im, x1, y, 12, ICE)
                dot(im, x2, y, 12, COPPER)
                label(im, 1823, y + 12, f"{left:.1f}%  →  {right:.1f}%", PALE, 35, u, anchor="rs")
            for i in range(6):
                label(im, 345 + i * 200, 890, f"{i * 10}%", MUTE, 24, anchor="ms")
            foot(im, "BLUE    /    STEPPED RINGS", "ORANGE    /    SHAPED MAGNETS")
        elif key == "lag":
            im = self.cam.shot(
                self.ds["05"],
                yaw=2,
                pitch=1,
                roll=0,
                x=0.31,
                y=0.01,
                z=48,
                size=131,
                energy=0.68,
                cut=0,
            )
            shade(im, (0, 0, 903, H), 390, 883, 0.99)
            side(
                im,
                "PLUME TRANSIT DELAY",
                ["0.665 → 0.848"],
                ["Correlation of anode current", "with exit thrust after alignment"],
            )
            arrow(im, 900, 912, 1689, 912, ASH, 2)
            dot(im, 900 + 785 * (p * 2.9 % 1), 912, 10, COPPER)
            label(im, 898, 968, "ANODE", ASH, 24)
            label(im, 1687, 968, "FAR BOUNDARY", ASH, 24, anchor="rs")
        else:
            return self.search(s, t, p)
        return im

    @cached_property
    def field_cards(self):
        d = self.ds["05"]
        with np.load(SOURCE / "episodes" / d.rec["episode_file"]) as f:
            fields = f["target_fields"]
        # Display limits for six different physical observables. No synthetic fields.
        limits = [(0, 500), (13, 20), (13, 20), (0, 70), (-12, 12), (0, 30)]
        return [
            plane(d, (v - lo) / (hi - lo), VOLT if j in (0, 3, 4) else DENSITY, (290, 226))
            for j, (v, (lo, hi)) in enumerate(zip(fields, limits))
        ]

    @cached_property
    def blind(self):
        return [
            json.loads(f.read_text()) for f in sorted((SOURCE / "results").glob("cv2_v3p_*.json"))
        ]

    @cached_property
    def angular(self):
        return [
            json.loads((SOURCE / "signoff_3d3v/results" / f"cv2_v3p_{k}_3d3v.json").read_text())
            for k in ORDER
        ]

    def search(self, s, t, p):
        key = s["id"]
        im = page()
        if key in ("corpus", "search"):
            import atlas

            u = t - s["cues"][0]["at"]
            field = key == "corpus"
            im = atlas.sheet(self.training if field else self.plans, 3.98 * p, field)
            label(
                im,
                95,
                335,
                "DESIGN DATASET" if field else "BLIND SEARCH",
                ICE if field else COPPER,
                28,
            )
            text(im, 73, 607, "1,926" if field else "8,192", 260, "Semibold")
            text(im, 91, 730, "longer PIC runs" if field else "unseen designs", 72, "Medium")
            text(
                im,
                91,
                824,
                "10–15 µs   /   300–700 V" if field else "7 min 6 s on a laptop",
                54,
                "Medium",
                PALE,
            )
            foot(
                im,
                "ION DENSITY    /    TRAINING AND EVALUATION"
                if field
                else "SHORTLIST    /    MAGNET PROFILES",
            )
        elif key == "sample":
            label(im, 91, 273, "ONE SIMULATION RECORD", COPPER, 26)
            text(im, 82, 415, "Six fields.", 94, "Semibold")
            text(im, 82, 517, "Four targets.", 94, "Semibold")
            for j, s0 in enumerate(["Thrust", "Anode current", "Plume divergence", "Wall erosion"]):
                u = out((p - 0.12 * j - 0.15) / 0.34)
                label(im, 92, 625 + j * 72, f"0{j + 1}", ICE, 28, u)
                text(im, 167, 628 + j * 72, s0, 42, "Medium", INK, u)
            for j, (image, phrase) in enumerate(
                zip(
                    self.field_cards,
                    [
                        "Potential",
                        "Electron density",
                        "Ion density",
                        "Electron temperature",
                        "Radial ion velocity",
                        "Axial ion velocity",
                    ],
                )
            ):
                x = 903 + 319 * (j % 3)
                y = 254 + 362 * (j // 3)
                im.paste(
                    fade(image, out((p - j * 0.054) / 0.29)), (x + (290 - image.width) // 2, y)
                )
                label(im, x + 145, y + 283, phrase, PALE, 22, anchor="ms")
            foot(im, "FIELD EXAMPLE    /    DESIGN 05", "INDIVIDUAL COLOR SCALES")
        elif key == "ensemble":
            heading(im, "AI TWIN V3    /    NEURAL OPERATORS", "Five estimates for one design")
            names = ["U-FNO", "Transolver", "U-FNO", "Transolver", "Transolver XL"]
            x0 = 429
            x1 = 1270
            for j, model in enumerate(names):
                y = 426 + 104 * j
                c = ICE if j < 2 else SEA
                for x, xx, ya, yb in [(x0, 675, 635, y), (1112, x1, y, 635)]:
                    rule(im, x, ya, xx, yb, LINE, 3)
                    u = (p * 2.15 - j * 0.08) % 1
                    dot(im, mix(x, xx, u), mix(ya, yb, u), 7, c)
                fit(im, 896, y + 14, model, 43, 393, "Medium", c, anchor="ms")
            text(im, 89, 624, "27 inputs", 56, "Semibold")
            label(im, 93, 687, "ONE THRUSTER", ASH, 24)
            text(im, 1348, 616, "Mean ± spread", 57, "Semibold")
            label(im, 1354, 681, "ACROSS FIVE MODELS", ASH, 25)
            foot(im, "BLUE    /    FINE-TUNED", "GREEN    /    TRAINED FROM SCRATCH")
        elif key == "formula":
            heading(im, "DERIVED METRIC    /    DESIGN 05", "How much input power becomes thrust?")
            fit(im, 97, 620, "Anode efficiency", 57, 500)
            text(im, 633, 625, "=", 80, "Regular", ASH)
            text(im, 1274, 530, "Thrust²", 77, "Semibold", ICE, anchor="ms")
            rule(im, 764, 585, 1799, 585, ASH, 4)
            fit(
                im,
                1274,
                679,
                "2 × mass flow × anode power",
                61,
                1024,
                "Medium",
                INK,
                out((p - 0.3) / 0.35),
                "ms",
            )
            text(im, 98, 857, "12.01 mN", 56, "Semibold", ICE)
            text(im, 583, 857, "0.440 mg/s", 56, "Semibold", INK)
            text(im, 1081, 857, "339 W", 56, "Semibold", INK)
            text(im, 1809, 857, "48.4%", 69, "Semibold", COPPER, out((p - 0.58) / 0.36), "rs")
            foot(im, "ORIGINAL SIMULATION    /    ROUNDED INPUTS")
        elif key == "holdout":
            heading(
                im,
                "MODEL EVALUATION    /    385 HELD-OUT DESIGNS",
                "How far off were the predictions?",
                "Median absolute errors on the reported 95% inlier set",
            )
            for j, (title, number, units) in enumerate(
                [
                    ("Thrust", "1.20", "mN"),
                    ("Divergence", "1.79", "degrees"),
                    ("Anode efficiency", "2.01", "percentage points"),
                ]
            ):
                x = 90 + 600 * j
                if j:
                    rule(im, x - 49, 470, x - 49, 838, LINE)
                u = out((p - j * 0.14) / 0.38)
                text(im, x, 539, title, 45, "Medium", ASH)
                text(im, x - 9, 732 + 25 * (1 - u), number, 169, "Semibold", ICE, u)
                text(im, x, 826, units, 42, "Medium", INK, u)
            foot(im, "THE ERROR FOR AN INDIVIDUAL DESIGN CAN BE LARGER")
        elif key == "guard":
            heading(
                im, "PROSPECTIVE TEST    /    21 RECORDED ATTEMPTS", "Which simulations finished?"
            )
            for j, d in enumerate(self.blind):
                x = 164 + 148 * (j % 7)
                y = 494 + 148 * (j // 7)
                ok = d["status"] == "ok"
                c = ICE if ok else COPPER
                if "Courant" in (d.get("error") or ""):
                    c = (248, 212, 116)
                u = out((p - 0.014 * j) / 0.24)
                dot(im, x, y, 56 * u, tuple(int(v * 0.24) for v in c))
                label(im, x, y + 12, d["design_id"][-2:], c, 35, u, anchor="ms")
            for j, (num, reason, c) in enumerate(
                [
                    ("11", "completed", ICE),
                    ("09", "voltage stops", COPPER),
                    ("01", "cell-crossing stop", (248, 212, 116)),
                ]
            ):
                y = 523 + 143 * j
                text(im, 1191, y, num, 76, "Semibold", c)
                text(im, 1318, y, reason, 44, "Medium", INK)
            foot(im, "DESIGN IDS    /    ARCHIVED JOB RECORDS", "11 OF 21 COMPLETED")
        elif key == "race":
            return self.comparison(15 * p, standalone=True)
        elif key == "wear":
            return self.comparison(16.02 + min(5.9, p * 6.0))
        elif key == "winner":
            if t < s["cues"][1]["at"]:
                return self.result(min(5.55, p * 12))
            im = self.hero(
                "05",
                p,
                "EROSION PROJECTION",
                ["94,000 h"],
                ["Wall thickness divided by", "the simulated wear rate."],
                kind="bore",
            )
            foot(im, "DESIGN 05    /    ORIGINAL TRIAL", "NO HARDWARE ENDURANCE TEST")
        elif key == "three":
            heading(
                im,
                "3D POSITION    /    3D VELOCITY",
                "A separate test around the channel",
                "40,000 steps    /    200 ns    /    Angular modes 0–4",
            )
            x0 = 121
            y0 = 839
            w = 1020
            h = 339
            label(im, x0, 461, "NON-AXISYMMETRIC ENERGY FRACTION", ASH, 23)
            mx = max(max(a["non_axisym_frac"] for a in d["history"]) for d in self.angular)
            dr = ImageDraw.Draw(im)
            for frac in [0, 0.5, 1]:
                y = y0 - frac * h
                rule(im, x0, y, x0 + w, y, GRID, 2)
                label(im, x0 + 4, y - 8, f"{100 * mx * frac:.2f}%", ASH, 20)
            for j, (d, c) in enumerate(zip(self.angular, (COPPER, ICE, SEA))):
                points = [
                    (x0 + v["t_ns"] * w / 200, y0 - h * v["non_axisym_frac"] / mx)
                    for v in d["history"]
                    if v["t_ns"] <= 200 * min(1, 1.13 * p)
                ]
                if len(points) > 1:
                    dr.line(points, c, 4)
                    dot(im, *points[-1], 7, c)
                y = 576 + j * 105
                label(im, 1262, y, "DESIGN " + ORDER[j], c, 30)
                label(im, 1824, y, f"{d['late_alpha_eff_exit_cusp']:.3f}", c, 35, anchor="rs")
            for j in range(5):
                label(im, x0 + w * j / 4, 900, str(50 * j) + " ns", ASH, 23, anchor="ms")
            label(im, 1262, 461, "EXIT-CUSP TRANSPORT    /    α", ASH, 23)
            foot(im, "NO PRESCRIBED ANOMALOUS TRANSPORT", "SEPARATE FROM THE 15 µs RUNS")
        elif key == "repeat":
            heading(
                im,
                "REPEATABILITY    /    SAME INPUTS AND SEEDS",
                "The reruns gave different answers.",
            )
            for j, desc in enumerate(["DESIGN", "THRUST    /    mN", "ANODE EFFICIENCY"]):
                label(im, [91, 532, 1225][j], 440, desc, ASH, 29)
            for i, k in enumerate(["05", "06", "11"]):
                d = self.ds[k]
                y = 557 + i * 136
                rule(im, 87, y - 76, 1829, y - 76, GRID, 2)
                text(im, 91, y, k, 55, "Medium", INK)
                for x, group, metric, unit in [
                    (532, "objectives", "thrust_mn", ""),
                    (1225, "constraints", "anode_efficiency_pct", "%"),
                ]:
                    u = out((p - 0.125 * i) / 0.35)
                    label(im, x, y, f"{d.rec[group][metric]:.1f}{unit}", ICE, 52)
                    label(im, x + 213, y, "→", MUTE, 53)
                    label(im, x + 321, y, f"{d.rerun[group][metric]:.1f}{unit}", COPPER, 52, u)
            foot(im, "BLUE    /    ORIGINAL TRIAL", "ORANGE    /    NEW RECORDING")
        elif key == "spikes":
            # Hold a real flagged sample long enough for the viewer to find the spike.
            k = round(275 + 38 * ease(p / 0.34) + 161 * ease((p - 0.61) / 0.39))
            raw = self.review.frame(k)
            im.paste(raw.crop((0, 135, W, 1035)).resize((1574, 738)), (173, 221))
            label(im, 92, 200, "DESIGN 11    /    POTENTIAL EXTREMA", COPPER, 28)
            label(im, 1825, 200, f"{self.ds['11'].times[k]:07.4f} µs", INK, 31, anchor="rs")
            foot(im, "23 OF 1,415 SAMPLES OUTSIDE LIMITS    /    THREE DESIGNS", "ALL ON AXIS")
        else:
            return self.desktop(s, t, p)
        return im

    def desktop(self, s, t, p):
        """Follow the recorded Studio session. Locations use the 1600 x 960 CSS viewport."""
        key = s["id"]
        im = page()
        a = max(0, t - s["cues"][0]["at"])

        def at(i):
            return t - s["cues"][i]["at"]

        def viewport(name, start, end, progress=None, box=(636, 188, 1196, 742)):
            x, y, w, h = box
            k = ease(p if progress is None else progress)
            view = img(BASE / "stills" / (name + ".png"))
            coords = [mix(i, j, k) * 1.6 for i, j in zip(start, end)]
            im.paste(crop(view, (w, h), *coords), (x, y))
            ImageDraw.Draw(im).rectangle([x - 1, y - 1, x + w, y + h], outline=LINE, width=2)

        def intro(tag, lines, info):
            label(im, 87, 302, tag, COPPER, 26)
            for j, line in enumerate(lines):
                fit(im, 81, 421 + 85 * j, line, 79, 513)
            for j, line in enumerate(info):
                fit(im, 87, 638 + 49 * j, line, 34, 505, "Regular", PALE)

        if key == "studio":
            focus = ease((a - 1.6) / 5.2)
            viewport(
                "workbench" if at(2) < 1.6 else "probe", (800, 480, 1600), (797, 403, 941), focus
            )
            intro("AI TWIN V3", ["Design 05"], ["Five local models", "401 V   /   Xenon"])
            for j, (word, c) in enumerate(
                [("Electric potential", COPPER), ("Electron density", ICE)]
            ):
                k = out((at(2) - j * 2.37 + 0.28) / 0.54)
                dot(im, 98, 795 + j * 60, 8, c if k else GRID)
                text(im, 130, 806 + j * 60, word, 35, "Medium", c, k)
            foot(im, "STUDIO    /    LOCAL INFERENCE", "SPLIT VIEW")
        elif key == "cad":
            first = at(2) < 1.55
            viewport(
                "cad" if first else "magnet",
                (724, 411, 1404),
                (511, 334, 1028),
                sat((a - 2.8) / 6.2),
            )
            intro(
                "ENGINEERING VIEW",
                ["Bore and", "magnets"],
                ["Equal radial and axial", "scales preserve the", "channel geometry."],
            )
            foot(
                im,
                "STUDIO    /    GEOMETRY INSPECTOR",
                "BORE GEOMETRY" if first else "MAGNETS AND BEVELS",
            )
        elif key == "voltage":
            rows = [
                ("workbench", 401, "6.63"),
                ("vol425", 425, "6.97"),
                ("vol450", 450, "7.33"),
                ("vol475", 475, "7.68"),
                ("vol500", 500, "8.01"),
            ]
            j = sum(a > k for k in (1.2, 2.1, 3.0, 3.9))
            name, value, thrust = rows[j]
            viewport(name, (780, 465, 1550), (713, 458, 1272))
            label(im, 89, 278, "ANODE VOLTAGE", COPPER, 27)
            text(im, 78, 414, str(value) + " V", 124, "Semibold")
            label(im, 89, 542, "PREDICTED THRUST", ASH, 27)
            text(im, 78, 651, thrust + " mN", 91, "Semibold", ICE)
            for n in range(5):
                x = 96 + 111 * n
                y = 865 - (float(rows[n][2]) - 6.63) * 91
                if n < j:
                    rule(im, x, y, x + 111, 865 - (float(rows[n + 1][2]) - 6.63) * 91, ICE, 4)
                dot(im, x, y, 8 if n != j else 12, COPPER if n == j else ICE if n < j else LINE)
                label(im, x, 922, str(rows[n][1]), ASH, 23, anchor="ms")
            foot(im, "STUDIO    /    OPERATING POINT", "AI ESTIMATES    /    NO PIC RUN")
        elif key == "plan":
            viewport("configure", (799, 378, 1275), (744, 266, 810), sat(a / 4.4))
            intro(
                "RUN SETTINGS",
                ["Plan a", "PIC check"],
                ["Save the geometry,", "operating point and", "prediction together."],
            )
            foot(im, "STUDIO    /    INPUT SNAPSHOT", "LOCAL CPU    /    QUICK CASE")
        elif key == "quick":
            first = at(1) < 0
            if first:
                viewport("launched", (800, 490, 1568), (837, 526, 1270), a / 3.4)
            else:
                viewport("quick", (790, 420, 1060), (790, 392, 995), at(1) / 5.8)
            intro(
                "LOCAL CPU",
                ["60 steps"],
                ["Transient fields only.", "Steady performance", "remains unscored."],
            )
            foot(
                im,
                "STUDIO    /    QUICK CHECK",
                "RUNNING" if first else "COMPLETE    /    TRANSIENT",
            )
        elif key == "validate":
            viewport("compare", (777, 271, 1110), (789, 270, 987), a / 6)
            label(im, 85, 272, "ARCHIVED RUN    /    05", COPPER, 26)
            for j, (word, value, c) in enumerate(
                [
                    ("AI TWIN", "6.63 mN", ICE),
                    ("ARCHIVED PIC", "12.01 mN", INK),
                    ("THRUST ERROR", "−44.8%", COPPER),
                ]
            ):
                k = out((at(j + 1) + 0.16) / 0.57)
                label(im, 88, 378 + 192 * j, word, ASH, 25, k)
                text(im, 80, 473 + 192 * j, value, 86, "Semibold", c, k)
            foot(im, "STUDIO    /    RETROSPECTIVE COMPARISON", "ENSEMBLE SPREAD    /    ±0.38 mN")
        elif key == "maps":
            label(im, 91, 199, "ELECTRIC POTENTIAL    /    VOLTS", COPPER, 25)
            label(im, 1827, 199, "97 × 129    /    SHARED PLASMA NODES", ASH, 24, anchor="rs")
            viewport("maps", (790, 511, 1050), (790, 511, 982), p, box=(87, 257, 1745, 623))
            for j, word in enumerate(["AI Twin", "Archived PIC", "Twin − PIC"]):
                k = out((a - (0 if j != 2 else s["cues"][1]["at"])) / 0.69)
                x = 378 + 583 * j
                label(im, x, 946, word, ICE if j < 2 else COPPER, 32, k, anchor="ms")
            foot(
                im,
                "SHARED FIELD SCALE    /    FIRST TWO MAPS",
                "MEAN ABSOLUTE ERROR    /    14.78 V",
            )
        elif key == "learn":
            heading(im, "LOCAL TRAINING DATA", "Which runs can teach the next model?")
            flow(
                im,
                [
                    ("New PIC run", "Saved prediction"),
                    ("Quality checks", "Stable and eligible"),
                    ("Train candidate", "Separate weights"),
                    ("Evaluate", "Held-out designs"),
                ],
                p,
                y=495,
            )
            rule(im, 94, 808, 1829, 808, GRID, 2)
            text(
                im,
                91,
                895,
                "Imported runs stay in the comparison archive.",
                43,
                "Medium",
                PALE,
                out(at(1) / 0.8),
            )
            foot(im, "STUDIO    /    LOCAL RETRAINING", "ACTIVE MODEL UNCHANGED")
        elif key == "tools":
            heading(im, "OPEN SOURCE    /    MIT LICENSE", "Run GraPHIC locally")
            items = [
                ("QUICK TEST", "graphic run git-optics --quick --device cpu"),
                ("INSTALL STUDIO", 'python -m pip install "graphic-pic[studio]"'),
                ("DOWNLOAD THE TWIN", "graphic models download"),
                ("OPEN STUDIO", "graphic studio --open"),
            ]
            # The quick command assumes an existing CLI installation.
            for j, k in enumerate([1, 2, 3, 0]):
                tag, line = items[k]
                y = 484 + j * 118
                alpha = out((a - j * 0.72) / 1.15)
                rule(im, 86, y - 67, 1828, y - 67, GRID, 2)
                label(im, 89, y, tag, ASH, 26, alpha)
                label(im, 541, y, "$", COPPER, 39, alpha)
                label(im, 599, y, line, INK, 39, alpha)
            foot(im, "GITHUB.COM/TERRORPROFORMA/GRAPHIC", "PYTHON    /    CLI    /    STUDIO")
        elif key == "conclusion":
            im = self.cam.shot(
                self.ds["05"],
                yaw=56 - 38 * ease(p),
                pitch=11,
                roll=-9 + 11 * p,
                z=33,
                x=0.39,
                y=0.035,
                distance=240,
                size=116,
                cut=20 + 28 * ease(p),
                energy=0.22 * (1 - p),
                spread=4 * ease(p),
                light=0.69,
            )
            shade(im, (0, 0, 999, H), 508, 998, 0.99)
            side(
                im,
                "DESIGN 05    /    NEXT EXPERIMENT",
                ["Test the", "hardware."],
                ["Measure thrust at 401 V.", "Track wear on the ceramic."],
            )
            foot(im, "PROPOSED EXPERIMENT    /    SIMULATED DESIGN")
        elif key == "close":
            pose = {
                "yaw": 36 - 24 * ease(p),
                "pitch": 6 + 4 * p,
                "roll": -9 + 15 * p,
                "z": 43,
                "x": 0.38,
                "y": 0.025,
                "distance": 233,
                "size": 123 - 23 * ease(p),
            }
            im = self.streamlines("05", a * 1.3, pose, 0.72, cut=0, light=0.69, energy=0.73)
            shade(im, (0, 0, 1090, H), 445, 1090, 0.99)
            mark(im, 96, 326, 1.34, COPPER)
            label(im, 182, 337, "FROM PARTICLES TO PROPULSION", ASH, 28)
            text(im, 78, 565, "GraPHIC", 193, "Bold")
            text(im, 91, 679, "Angus Muffatti", 56, "Medium", PALE)
            label(im, 89, 908, "github.com/terrorproforma/GraPHIC", ICE, 32, out(a / 2.1))
            label(im, 90, 982, "SIMULATED FIELDS    /    ILLUSTRATIVE FLOW TRACERS", ASH, 21)
        else:
            raise KeyError(key)
        return im
