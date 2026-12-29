"""Thirty-second portrait cut. Recompose the cameras and the data for phones."""

import numpy as np
from film import ORDER
from layout import (
    ASH,
    BG,
    COPPER,
    FPS,
    ICE,
    INK,
    LINE,
    ease,
    fade,
    label,
    mark,
    out,
    rule,
    shade,
    text,
    voltage_key,
)
from PIL import Image
from scipy.io import wavfile

WIDTH, HEIGHT = 1080, 1920
SIZE = WIDTH, HEIGHT


def edit_score(full, dst):
    """Keep all twelve seconds of the current sonification locked to the pictures."""
    rate, audio = wavfile.read(full)
    result = np.zeros((30 * rate, 2), np.float64)
    n = int(0.032 * rate)
    ramp = np.linspace(0.0, 1.0, n)[:, None]
    for at, start, length in ((0, 0, 6), (6, 22, 16), (22, 48, 4), (26, 56, 4)):
        j, i = at * rate, start * rate
        result[j : j + length * rate] = audio[i : i + length * rate]
        if at:
            result[j - n : j] = result[j - n : j] * (1 - ramp) + audio[i - n : i] * ramp
    wavfile.write(dst, rate, np.rint(result).astype(np.int16))


def header(im, s):
    mark(im, 80, 177, 1.04, ICE)
    text(im, 143, 191, "GraPHIC", 42, "Bold")
    label(im, 932, 188, s, ASH, 27, anchor="rs")


def hero(film, t, first):
    key = "11" if first else "05"
    d = film.ds[key]
    u = out(t / 1.85) if first else ease(t / 4)
    pose = {
        "yaw": 57 - 32 * u - 1.5 * t if first else 34 - 20 * u,
        "pitch": 6 + 4 * u,
        "roll": -28 + 10 * u if first else 18 - 12 * u,
        "z": 32 + 6 * u,
        "size": 117 + 68 * u + 2 * t if first else 191 + 7 * u,
        "distance": 222,
        "x": -0.013,
        "y": 0.006,
    }
    im = film.streamlines(
        key,
        t * 1.6,
        pose,
        0.42 if first else 0.68,
        cut=48 if first else 0,
        energy=0.12 if first else 0.7,
        light=0.63,
        width=WIDTH,
        height=HEIGHT,
    )
    shade(im, (0, 0, WIDTH, 720), 335, 720, 0.96, 1)
    shade(im, (0, 1200, WIDTH, 720), 388, 0, 0.99, 1)
    header(im, f"DESIGN {key}   /   {d.voltage:.0f} V")
    a = out((t - (0.55 if first else 0)) / 0.46)
    value = (
        f"{d.rec['objectives']['thrust_mn']:.1f} mN"
        if first
        else f"{d.rec['constraints']['anode_efficiency_pct']:.1f}%"
    )
    text(im, 64, 465 + 24 * (1 - a), value, 186, "Semibold", INK, a)
    if first:
        text(im, 78, 1434, "The most thrust.", 84, "Semibold", INK, out((t - 1.45) / 0.5))
        text(im, 78, 1534, "It still lost.", 84, "Semibold", COPPER, out((t - 3.1) / 0.5))
    else:
        text(im, 76, 1434, "Anode efficiency", 84, "Semibold", INK, a)
        text(
            im,
            80,
            1534,
            f"{d.rec['objectives']['thrust_mn']:.1f} mN at {d.voltage:.0f} V",
            68,
            "Medium",
            ICE,
            a,
        )
    label(im, 84, 1620, "ORIGINAL SIMULATION   /   ION FLOW TRACERS", ASH, 27, a)
    return fade(im, 1 - ease((t - 5.76) / 0.24)) if first else im


def race(film, t):
    verdict = t >= 12
    us = min(15, t * 15 / (12 - 1 / FPS))
    im = Image.new("RGB", SIZE, BG)
    header(im, "ORIGINAL TRIAL" if verdict else "PIC–MCC RERUNS")
    text(im, 76, 320, "Projected wall life" if verdict else "Three AI picks", 81, "Semibold")
    if verdict:
        text(im, 80, 400, "Minimum 1,000 hours", 48, "Medium", ASH)
    else:
        label(im, 83, 391, "ION DENSITY", ASH, 30)
        text(im, 940, 395, f"{us:05.2f} µs", 49, "mono", ICE, anchor="rs")
    for j, key in enumerate(ORDER):
        d = film.ds[key]
        y = 450 + 375 * j
        rule(im, 80, y, 947, y, LINE)
        k = ease((t - 12) / 0.66)
        shot = film.cam.shot(
            d,
            yaw=8 + 7 * us / 15 + 14 * k,
            pitch=3,
            roll=0,
            z=51,
            size=111,
            cut=0,
            width=619,
            height=350,
            us=None if verdict else min(us, d.times[-1]),
            distance=265,
            x=-0.055,
            light=0.7,
        )
        for box, start, end, axis in [
            ((0, 0, 619, 36), 0, 36, 1),
            ((0, 314, 619, 36), 36, 0, 1),
            ((0, 0, 66, 350), 0, 66, 0),
            ((553, 0, 66, 350), 66, 0, 0),
        ]:
            shade(shot, box, start, end, 1, axis)
        im.paste(shot, (380, y + 7))
        label(im, 84, y + 121, f"DESIGN  {key}", ASH, 30)
        if verdict:
            h = d.rec["constraints"]["wall_lifetime_khr"] * 1000
            c = ICE if h >= 1000 else COPPER
            value = f"{h:,.0f} h" if h < 1000 else f"{round(h, -3):,.0f} h"
            text(im, 78, y + 211, value, 68, "Semibold", c, out((t - 12 - j * 0.22) / 0.35))
            label(im, 84, y + 274, f"{d.rec['objectives']['thrust_mn']:.1f} mN", INK, 30)
        else:
            text(im, 80, y + 211, f"{d.voltage:.0f} V", 72, "Semibold")
            rule(im, 85, y + 269, 344, y + 269, LINE, 3)
            rule(im, 85, y + 269, 85 + 259 * us / 15, y + 269, ICE, 4)
            for when in d.excursions:
                x = 85 + 259 * when / 15
                rule(im, x, y + 248, x, y + 265, COPPER, 4)
    if verdict:
        label(im, 84, 1620, "ESTIMATED FROM SIMULATED EROSION", ASH, 26)
    elif any(len(d.excursions) for d in film.ds.values()):
        voltage_key(im, 84, 1620)
    return im


def frame(film, t):
    if t < 6:
        return hero(film, t, True)
    if t < 22:
        return race(film, t - 6)
    if t < 26:
        return hero(film, t - 22, False)
    u = ease((t - 26) / 4)
    im = film.cam.shot(
        film.ds["05"],
        width=WIDTH,
        height=HEIGHT,
        yaw=47 + 33 * u,
        pitch=5,
        roll=-12 + 32 * u,
        size=226 - 30 * u,
        spread=10 * (1 - u),
        z=37 - 8 * u,
        cut=46,
        light=0.62,
        energy=0,
        y=0.018,
    )
    mark(im, 83, 222, 1.22, COPPER)
    label(im, 164, 233, "OPEN SOURCE   /   MIT LICENSE", INK, 31)
    text(im, 68, 441, "GraPHIC", 182, "Bold")
    text(im, 80, 1446, "Simulate your own thruster.", 60, "Medium")
    text(im, 80, 1551, "pip install graphic-pic", 47, "mono", ICE)
    label(im, 84, 1627, "github.com/terrorproforma/GraPHIC", ASH, 33)
    return fade(im, 1 - ease((t - 29.5) / 0.5))
