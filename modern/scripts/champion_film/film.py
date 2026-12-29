"""GraPHIC / First Light. Time in seconds, with hard cuts on a 120 BPM grid."""

from functools import cached_property

import atlas
from layout import (
    ASH,
    BG,
    COPPER,
    FPS,
    ICE,
    INK,
    LINE,
    H,
    W,
    axis,
    badge,
    ease,
    fade,
    graph,
    label,
    mark,
    out,
    rule,
    sat,
    shade,
    text,
    voltage_key,
)
from PIL import Image
from tracers import Tracers
from volume import Camera, Design

ORDER = ("11", "06", "05")


class Film:
    duration = 60

    def __init__(self, capture_dir):
        if capture_dir is None:
            raise ValueError("A final cut requires all three time-resolved captures")
        self.ds = {k: Design(k, capture_dir) for k in ORDER}
        peak = max(s["thrust_exit_mn"] for d in self.ds.values() for s in d.trace)
        self.ymax = max(65, 5 * (int(peak / 5) + 1))
        self.cam = Camera(W, H)

    @cached_property
    def training(self):
        return atlas.training()

    @cached_property
    def plans(self):
        return atlas.plans()

    @cached_property
    def flows(self):
        return {k: Tracers(self.ds[k]) for k in ["05", "11"]}

    def streamlines(self, key, t, pose, gain, **kw):
        im = self.cam.shot(self.ds[key], **pose, **kw)
        return self.flows[key].draw(self.cam, im, t, pose, gain)

    def intro(self, t):
        # Start inches from the exhaust aperture, then pull back to see the stack.
        d = self.ds["11"]
        u = out(t / 2.1)
        pose = {
            "yaw": 60 - 39 * u - 1.9 * t,
            "pitch": 5 + 1.1 * t,
            "roll": 18 - 2.1 * t,
            "z": 49 - 14 * u,
            "distance": 175 + 53 * u,
            "size": 38 + 51 * u + 1.4 * t,
            "x": -0.16 + 0.50 * u,
            "y": 0.005,
        }
        im = self.streamlines("11", t * 1.6, pose, 0.38, light=0.53, cut=48, energy=0.11)
        shade(im, (0, 0, 1020, H), 310, 980, 0.95 * ease(t / 1.3))
        a = out((t - 0.98) / 0.60)
        label(im, 95, 327, f"DESIGN 11    /    {d.voltage:.0f} V", ICE, 28, a)
        text(
            im,
            82,
            533 + 38 * (1 - a),
            f"{d.rec['objectives']['thrust_mn']:.1f} mN",
            161,
            "Semibold",
            INK,
            a,
        )
        b = out((t - 1.48) / 0.52)
        text(im, 91, 634 + 26 * (1 - b), "The most thrust.", 70, "Medium", INK, b)
        c = out((t - 3.09) / 0.4)
        text(im, 91, 720 + 24 * (1 - c), "It still lost.", 70, "Medium", COPPER, c)
        label(im, 94, 994, "ORIGINAL SIMULATION    /    ION FLOW TRACERS", ASH, 22, a)
        return fade(im, 1.0 - ease((t - 5.75) / 0.24))

    def title(self, t):
        u = ease(t / 4)
        im = self.cam.shot(
            self.ds["05"],
            yaw=66 - 38 * u,
            pitch=7.0,
            roll=-24 + 9 * u,
            z=30.0,
            distance=218,
            size=98,
            x=0.415,
            y=0.02,
            spread=13 * (1.0 - u),
            cut=45 * (1 - u),
            energy=0,
            light=0.72,
        )
        shade(im, (0, 0, 1080, H), 240, 1060, 0.84)
        a = out(t / 0.68)
        mark(im, 95, 325, a * 1.21, COPPER)
        label(im, 175, 334, "OPEN SOURCE", INK, 27, a)
        text(im, 81, 556 + 28 * (1 - a), "GraPHIC", 200, "Bold", INK, a)
        a = out((t - 0.36) / 0.62)
        text(im, 93, 678 + 21 * (1 - a), "GPU plasma simulation", 58, "Medium", INK, a)
        text(im, 93, 750 + 21 * (1 - a), "for electric propulsion", 58, "Medium", INK, a)
        return im

    def montage(self, t, first):
        im = atlas.sheet(self.training if first else self.plans, t, first)
        color = ICE if first else COPPER
        a = out(t / 0.58)
        label(im, 99, 293, "01    /    TRAIN" if first else "02    /    SEARCH", color, 29, a)
        text(im, 82, 559 + 40 * (1 - a), "1,926" if first else "8,192", 258, "Semibold", INK, a)
        a = out((t - 0.26) / 0.6)
        s1, s2 = (
            ("plasma simulations", "for AI training and testing.")
            if first
            else ("new designs screened", "in 7 min 6 s on a laptop.")
        )
        text(im, 94, 692 + 32 * (1 - a), s1, 68, "Medium", INK, a)
        text(im, 94, 778 + 32 * (1 - a), s2, 68, "Medium", INK, a)
        rule(im, 100, 930, 100 + 680 * sat(t / 4), 930, color, 3)
        label(
            im,
            98,
            991,
            "ION DENSITY    /    SIMULATION DATASET"
            if first
            else "MAGNET LAYOUTS    /    SHORTLIST",
            ASH,
            23,
            a,
        )
        return im

    def comparison(self, t, *, standalone=False):
        # Trailer: four-second hardware reveal, twelve-second startup, six-second result.
        # Standalone: each simulated microsecond occupies exactly one second.
        startup = 15 if standalone else 12
        seconds = t if standalone else t - 4
        verdict = seconds - startup
        us = 15 * sat(seconds / (startup if standalone else startup - 1 / FPS))
        im = Image.new("RGB", (W, H), BG)
        a = out(t / 0.45)
        if seconds < 0:
            heading = "GraPHIC simulates three AI picks."
            badge(im, "03    /    VERIFY")
        elif verdict < 0 or standalone:
            heading = "The first 15 microseconds"
            badge(im, "XENON    /    PIC–MCC RERUNS    /    ION DENSITY")
        else:
            heading = "The walls must last 1,000 hours."
            badge(im, "04    /    ORIGINAL TRIAL    /    PROJECTED WALL LIFE")
        text(im, 84, 212 + 16 * (1 - a), heading, 80, "Medium", INK, a)
        if seconds >= 0 and (verdict < 0 or standalone):
            text(im, 1834, 209, f"{us:05.2f} µs", 57, "mono", ICE, anchor="rs")
        for i, key in enumerate(ORDER):
            d = self.ds[key]
            x = 80 + 600 * i
            center = x + 280
            y = 332
            u = out((t - 0.12 * i) / 1.55) if not standalone else 1.0
            final = ease(verdict / 0.7) if not standalone else 0
            local = min(us, d.trace[-1]["t_us"])
            sim_time = None if seconds < 0 or (not standalone and verdict >= 0) else local
            energy = 0 if seconds < 0 else 1.0
            yaw = 10 + 43 * (1 - u) + 6 * us / 15 + final * 9
            shot = self.cam.shot(
                d,
                yaw=yaw,
                pitch=4,
                roll=0,
                z=50,
                size=112,
                distance=310,
                x=0.01,
                y=0,
                energy=energy,
                cut=44 * (1 - u),
                light=0.74,
                us=sim_time,
                width=560,
                height=466,
            )
            shade(shot, (0, 0, 560, 45), 0, 45, 1.0, 1)
            shade(shot, (0, 421, 560, 45), 45, 0, 1.0, 1)
            # Soft boundaries where the field of view ends.
            shade(shot, (0, 0, 34, 466), 0, 34, 1.0)
            shade(shot, (526, 0, 34, 466), 34, 0, 1.0)
            im.paste(fade(shot, out((t - 0.12 * i) / 0.55)) if not standalone else shot, (x, y))
            if i:
                rule(im, x - 20, 278, x - 20, 956, (40, 49, 61), 1)
            label(im, x + 15, 310, f"DESIGN  {key}", INK, 29)
            label(im, x + 545, 310, f"{d.voltage:.0f} V", ASH, 27, anchor="rs")
            if seconds < 0:
                text(
                    im,
                    center,
                    881,
                    "Alumina" if key == "05" else "Boron nitride",
                    48,
                    "Medium",
                    INK,
                    u,
                    "ms",
                )
                label(
                    im,
                    center,
                    938,
                    f"{d.rec['params']['mass_flow_sccm']:.2f} sccm Xe",
                    ASH,
                    25,
                    u,
                    "ms",
                )
            elif verdict < 0 or standalone:
                graph(im, d, local, (x + 15, 825, 530, 105), maximum=self.ymax)
            else:
                b = out((verdict - i * 0.36) / 0.55)
                hours = d.rec["constraints"]["wall_lifetime_khr"] * 1000
                life = f"{hours / 1000:.0f},000 h" if hours > 1000 else f"{hours:.0f} h"
                text(
                    im,
                    center,
                    872 + 18 * (1 - b),
                    life,
                    81,
                    "Semibold",
                    ICE if hours >= 1000 else COPPER,
                    b,
                    "ms",
                )
                label(
                    im,
                    center,
                    940,
                    f"{d.rec['objectives']['thrust_mn']:.1f} mN    /    "
                    + ("PASSES" if hours >= 1000 else "FAILS"),
                    INK,
                    25,
                    b,
                    "ms",
                )
        if seconds >= 0 and (verdict < 0 or standalone):
            label(im, 94, 1007, f"EXIT THRUST    /    0–{self.ymax} mN", ICE, 24)
            if any(len(d.excursions) for d in self.ds.values()):
                voltage_key(im, 792, 1007)
            label(im, 1825, 1007, "TIME    /    0–15 µs", ASH, 24, anchor="rs")
        elif verdict >= 0:
            label(
                im,
                W // 2,
                1022,
                "WALL LIFE ESTIMATED FROM SIMULATED EROSION    /    RERUN VALUES DIFFER",
                ASH,
                23,
                anchor="ms",
            )
        return im

    def replay(self, t):
        d = self.ds["05"]
        u = min(1.0, t / 7.7)
        ts = u * d.trace[-1]["t_us"]
        im = self.cam.shot(
            d,
            yaw=1 + 25 * ease(u),
            pitch=2 + 4 * u,
            roll=-5 + 9 * u,
            z=46,
            size=104 + 6 * u,
            x=0.016,
            y=0.012,
            distance=250,
            cut=0,
            light=0.74,
            energy=1,
            us=ts,
        )
        shade(im, (0, 0, W, 185), 27, 185, 0.85, 1)
        shade(im, (0, 874, W, 206), 186, 0, 0.94, 1)
        badge(im, f"DESIGN 05 RERUN    /    {d.voltage:.0f} V    /    ION DENSITY")
        text(im, 87, 912, f"{ts:06.3f} µs", 56, "mono", ICE)
        if len(d.excursions):
            voltage_key(im, 1430, 912)
        axis(im, ts, d.trace[-1]["t_us"], d.excursions)
        return im

    def result(self, t):
        d = self.ds["05"]
        pose = {
            "yaw": 38 - 4.1 * t,
            "pitch": 7.0 - 0.85 * t,
            "roll": -17 + 3.2 * t,
            "z": 34,
            "distance": 240,
            "size": 92 + 1.5 * t,
            "x": 0.32,
            "y": 0.01,
        }
        im = self.streamlines("05", 1.6 * t, pose, 0.87, cut=0, light=0.66, energy=0.78)
        shade(im, (0, 0, 1060, H), 460, 1050, 0.90)
        a = out(t / 0.6)
        label(im, 98, 300, "DESIGN 05    /    TOP EFFICIENCY IN ORIGINAL TRIAL", ICE, 26, a)
        text(
            im,
            77,
            552 + 42 * (1 - a),
            f"{d.rec['constraints']['anode_efficiency_pct']:.1f}%",
            217,
            "Semibold",
            INK,
            a,
        )
        text(im, 94, 653, "Anode efficiency", 70, "Medium", INK, out((t - 0.4) / 0.58))
        b = out((t - 1.2) / 0.54)
        rule(im, 97, 734, 97 + 612 * b, 734, LINE)
        text(
            im,
            95,
            815,
            f"{d.rec['objectives']['thrust_mn']:.1f} mN at {d.voltage:.0f} V",
            54,
            "Regular",
            ICE,
            b,
        )
        efficiency = d.rerun["constraints"]["anode_efficiency_pct"]
        label(
            im, 96, 996, f"ION FLOW TRACERS    /    RERUN EFFICIENCY {efficiency:.1f}%", ASH, 22, b
        )
        return fade(im, 1.0 - ease((t - 5.6) / 0.4))

    def outro(self, t):
        im = self.cam.shot(
            self.ds["05"],
            yaw=70 + 14 * ease(t / 6),
            pitch=2,
            roll=10 * t,
            z=48,
            size=57 + 13 * ease(t / 6),
            x=0.632,
            cut=46,
            distance=220,
            light=0.36,
            energy=0.015,
        )
        shade(im, (0, 0, W, H), 380, 1590, 0.98)
        a = out(t / 0.68)
        mark(im, 102, 279, a * 1.3, COPPER)
        label(im, 186, 289, "OPEN SOURCE    /    MIT LICENSE", INK, 26, a)
        text(im, 85, 524 + 24 * (1 - a), "GraPHIC", 203, "Bold", INK, a)
        text(im, 99, 651, "Simulate your own thruster.", 54, "Medium", INK, a)
        b = out((t - 0.72) / 0.65)
        text(im, 99, 792, "pip install graphic-pic", 44, "mono", ICE, b)
        label(im, 101, 897, "github.com/terrorproforma/GraPHIC", ASH, 32, b)
        return fade(im, 1 - ease((t - 5.42) / 0.58))

    def frame(self, t):
        if t < 6:
            return self.intro(t)
        if t < 10:
            return self.title(t - 6)
        if t < 18:
            return self.montage((t - 10) % 4, t < 14)
        if t < 40:
            return self.comparison(t - 18)
        if t < 48:
            return self.replay(t - 40)
        if t < 54:
            return self.result(t - 48)
        return self.outro(t - 54)
