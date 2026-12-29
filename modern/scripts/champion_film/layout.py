"""Graphic treatment, common to the trailer and the three uncut runs."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
BG = (9, 12, 18)
INK = (246, 246, 241)
ASH = (181, 194, 206)
ICE = (137, 215, 255)
COPPER = (255, 150, 86)
LINE = (64, 75, 90)


def sat(x):
    return max(0.0, min(float(x), 1.0))


def ease(x):
    u = sat(x)
    return u * u * (3.0 - 2.0 * u)


def out(x):
    return 1.0 - (1.0 - sat(x)) ** 4


def mix(a, b, t):
    return a + (b - a) * t


@lru_cache(None)
def face(size, style):
    if style == "mono":
        return ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size)
    f = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", size)
    f.set_variation_by_name(style)
    return f


def text(im, x, y, s, sz, style="Medium", color=INK, a=1.0, anchor="ls", tracking=0):
    """Baseline coordinates. The alpha layer is local to the text bounds."""
    if a <= 0.001:
        return
    font = face(sz, style)
    d = ImageDraw.Draw(im)
    x, y = round(x), round(y)
    if not tracking and a >= 0.999:
        d.text((x, y), s, fill=color, font=font, anchor=anchor)
        return
    left, top, right, bottom = font.getbbox(s, anchor=anchor)
    extra = round((len(s) - 1) * tracking)
    pad = max(10, sz // 5)
    mask = Image.new("L", (right - left + 2 * pad + abs(extra), bottom - top + 2 * pad))
    drawer = ImageDraw.Draw(mask)
    offset_x = -left + pad
    if tracking:
        if anchor[0] != "l":
            raise ValueError("Tracking requires left alignment")
        for char in s:
            drawer.text(
                (offset_x, pad - top), char, font=font, anchor=anchor, fill=round(sat(a) * 255)
            )
            offset_x += font.getlength(char) + tracking
    else:
        drawer.text((offset_x, pad - top), s, font=font, anchor=anchor, fill=round(sat(a) * 255))
    im.paste(
        color,
        (x + left - pad, y + top - pad, x + left - pad + mask.width, y + top - pad + mask.height),
        mask,
    )


def label(im, x, y, s, color=ASH, sz=24, a=1.0, anchor="ls"):
    text(im, x, y, s, sz, "mono", color, a, anchor)


def rule(im, x1, y1, x2, y2, color=LINE, w=2):
    ImageDraw.Draw(im).line((round(x1), round(y1), round(x2), round(y2)), fill=color, width=w)


def mark(im, x=84, y=87, scale=1.0, color=INK):
    # Three converging sections echo the three magnet stages.
    d = ImageDraw.Draw(im)
    for i in range(3):
        x0 = x + scale * i * 16
        s = scale * (18 - i * 4)
        d.polygon(
            [
                (x0, y - s),
                (x0 + scale * 9, y - s + 3 * scale),
                (x0 + scale * 9, y + s - 3 * scale),
                (x0, y + s),
            ],
            fill=color,
        )


def badge(im, right, accent=ICE):
    mark(im, 86, 78, 0.83, accent)
    text(im, 136, 90, "GraPHIC", 34, "Bold")
    label(im, W - 84, 88, right, ASH, 24, anchor="rs")


def fade(im, factor):
    if factor >= 0.999:
        return im
    return im.point([int(i * sat(factor)) for i in range(256)] * 3)


def shade(im, box, start, stop, level=0.86, axis=0):
    x, y, w, h = box
    coords = np.arange((w, h)[axis])
    norm = np.clip((coords - start) / (stop - start), 0, 1)
    a = np.uint8(level * 255 * (1.0 - norm * norm * (3.0 - 2.0 * norm)))
    mask = Image.fromarray(a[None, :] if not axis else a[:, None]).resize(
        (w, h), Image.Resampling.NEAREST
    )
    im.paste(BG, (x, y, x + w, y + h), mask)


def voltage_key(im, x, y, count=None):
    rule(im, x, y - 20, x, y + 1, COPPER, 4)
    title = "POTENTIAL OUTSIDE LIMITS"
    if count is not None:
        title += f"  /  {count} FRAME" + ("S" if count != 1 else "")
    label(im, x + 15, y, title, COPPER, 22)


def axis(im, us, end, excursions, y=957):
    x1, x2 = 86, W - 86
    x = mix(x1, x2, us / end)
    draw = ImageDraw.Draw(im)
    draw.line((x1, y, x2, y), LINE, 2)
    draw.line((x1, y, x, y), ICE, 3)
    for i in range(61):
        X = mix(x1, x2, i / 60)
        h = 14 if i % 4 == 0 else 6
        draw.line((X, y + 3, X, y + 3 + h), ASH if i % 4 == 0 else LINE, 2)
        if i % 12 == 0:
            label(im, X, y + 51, f"{i // 4}", ASH, 22, anchor="ms")
    for t in excursions:
        xt = mix(x1, x2, t / end)
        rule(im, xt, y - 19, xt, y - 3, COPPER, 3)
    draw.ellipse((x - 7, y - 7, x + 7, y + 7), INK)


def graph(im, d, us, box, signal="thrust_exit_mn", maximum=65, color=ICE):
    x, y, w, h = box
    # Each thrust observation describes the preceding time interval.
    points = [(x, y + h)]
    for s in d.trace:
        if us <= 0:
            break
        v = y + h * (1.0 - s[signal] / maximum)
        points.extend([(points[-1][0], v), (x + w * min(s["t_us"], us) / 15.0, v)])
        if s["t_us"] >= us:
            break
    dr = ImageDraw.Draw(im)
    for l in (0, 0.5, 1):
        dr.line((x, y + h * l, x + w, y + h * l), LINE, 1)
    if len(points) > 1:
        dr.polygon(points + [(points[-1][0], y + h)], (16, 39, 57))
        dr.line(points, fill=color, width=4, joint="curve")
        X, Y = points[-1]
        dr.ellipse((X - 6, Y - 6, X + 6, Y + 6), fill=INK)
    for t in d.excursions:
        xt = x + w * t / 15.0
        rule(im, xt, y + h + 4, xt, y + h + 20, COPPER, 3)


def palette(colors):
    return np.array(
        [
            np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(colors)), col)
            for col in zip(*colors)
        ],
        dtype=np.uint8,
    ).T


VOLT = palette([BG, (57, 28, 81), (127, 47, 84), (211, 78, 53), (255, 160, 61), (255, 242, 182)])
DENSITY = palette(
    [BG, (36, 28, 100), (49, 80, 241), (62, 182, 242), (188, 248, 255), (248, 249, 248)]
)


def section(d, us, box):
    return plane(d, d.fields(us)[:, :, 1] / 800.0, VOLT, box)


def plane(d, a, lut, box, *, native=False):
    """Full mirrored z-r cut. Both axes use the same pixels per mm."""
    w, h = box
    zmax = d.params[23] * 128 / 68
    k = min(w / zmax, h / 96)
    width, height = round(zmax * k), round(96 * k)
    a = np.where(d.mask, a, 0)
    full = np.concatenate((a[:0:-1], a), axis=0)
    pic = Image.fromarray(lut[np.uint8(np.clip(full, 0, 1) * 255)]).resize(
        (width, height), Image.Resampling.NEAREST if native else Image.Resampling.BICUBIC
    )
    g = ImageDraw.Draw(pic)
    for sign in (-1, 1):
        outer, inner = [], []
        for z, r in d.layout.wall_profile_rz_m:
            inner.append((z * 1000 * k, height / 2 + sign * r * 1000 * k))
            outer.append(
                (z * 1000 * k, height / 2 + sign * (r + d.layout.wall_thickness_m) * 1000 * k)
            )
        g.polygon(inner + outer[::-1], (133, 144, 155))
        g.line(inner, INK, 2)
        for ring in d.layout.magnet_rings:
            pts = [
                (
                    ring[f"z_{side}_m"] * 1000 * k,
                    height / 2 + sign * ring[f"r_{io}_{side}_m"] * 1000 * k,
                )
                for side, io in [("a", "in"), ("a", "out"), ("b", "out"), ("b", "in")]
            ]
            g.polygon(pts, (34, 42, 55), outline=(97, 113, 132), width=1)
    return pic


def lab_frame(cam, d, elapsed):
    end = d.trace[-1]["t_us"]
    t = min(end, elapsed)
    us = t
    u = t / end
    # The film runs in real simulation time at one microsecond per second.
    im = cam.shot(
        d,
        yaw=5 + 12 * ease(u) + 14 * ease((elapsed - 15) / 2.7),
        pitch=2 + 5 * u,
        roll=0,
        x=0.264,
        y=0.028,
        z=52,
        size=130 - 4 * u,
        cut=0,
        distance=280,
        light=0.63,
        energy=1,
        us=us,
    )
    shade(im, (0, 0, 780, H), 490, 765, 0.98)
    shade(im, (0, 0, W, 214), 96, 214, 0.97, axis=1)
    shade(im, (0, 780, W, H - 780), 136, 0, 0.97, axis=1)
    badge(im, "CUSPED-FIELD THRUSTER    /    XENON    /    PIC–MCC")
    rule(im, 86, 127, 1834, 127)
    text(im, 84, 235, f"Design {d.key}", 84, "Semibold")
    label(
        im,
        90,
        286,
        f"{d.voltage:.0f} V    /    {d.rec['params']['mass_flow_sccm']:.2f} sccm    /    "
        + ("ALUMINA" if d.key == "05" else "BORON NITRIDE"),
        ASH,
        23,
    )
    panel = section(d, us, (452, 372))
    im.paste(panel, (84 + (464 - panel.width) // 2, 307))
    label(im, 86, 730, "ELECTRIC POTENTIAL", COPPER, 23)
    grad = Image.fromarray(VOLT[None, :, :]).resize((460, 8))
    im.paste(grad, (86, 750))
    label(im, 86, 794, "≤0 V", ASH, 22)
    label(im, 546, 794, "800+ V", ASH, 22, anchor="rs")
    label(im, 86, 897, "SIMULATION TIME", ASH, 23)
    text(im, 329, 901, f"{t:06.3f} µs", 44, "mono", INK)
    if len(d.excursions):
        voltage_key(im, 672, 897, len(d.excursions))
    label(im, 1834, 897, "ION DENSITY    /    AXISYMMETRIC VOLUME", ICE, 23, anchor="rs")
    axis(im, t, end, d.excursions)
    return fade(im, ease((18 - elapsed) / 0.32))
