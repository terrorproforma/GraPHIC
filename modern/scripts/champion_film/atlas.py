"""Moving contact sheets of training episodes and shortlisted magnet layouts."""

import json

import numpy as np
from layout import BG, COPPER, DENSITY, ICE, LINE, H, W, out, shade
from PIL import Image, ImageDraw
from volume import ROOT, SOURCE, resolve_cft_hempt_layout


def training():
    files = sorted((ROOT / "out/cft_hempt_cleanv2_s4a_clean_labels/episodes").glob("*.npz"))
    if len(files) != 1926:
        raise ValueError(f"Expected 1,926 campaign episodes, found {len(files)}")
    w, h, cols = 128, 102, 54
    canvas = Image.new("RGB", (w * cols, h * 36), BG)
    for i, idx in enumerate(np.random.default_rng(2022).permutation(len(files))):
        with np.load(files[idx]) as f:
            a = f["target_fields"][2]
        # Display the captured field on both sides of the symmetry axis.
        a = np.r_[a[:0:-1], a]
        tile = Image.fromarray(DENSITY[np.uint8(np.clip((a - 13.0) / 7.0, 0, 1) * 255)])
        canvas.paste(
            tile.resize((w - 7, h - 7), Image.Resampling.BILINEAR),
            ((i % cols) * w, (i // cols) * h),
        )
    return canvas


def plans():
    designs = json.loads((SOURCE / "plan.json").read_text())["designs"]
    w, h = 510, 510
    im = Image.new("RGB", (w * 8, h * 4), BG)
    dr = ImageDraw.Draw(im)
    for i, entry in enumerate(designs):
        l = resolve_cft_hempt_layout(
            entry["params"], radial_cells=96, channel_axial_cells=68, plume_axial_cells=60
        )
        x, y = i % 8 * w + 82, i // 8 * h + h // 2
        k = 5400
        dr.line((x - 35, y, x + 360, y), LINE, 2)
        for sign in (-1, 1):
            p1 = [(x + z * k, y + sign * r * k) for z, r in l.wall_profile_rz_m]
            p2 = [
                (x + z * k, y + sign * (r + l.wall_thickness_m) * k) for z, r in l.wall_profile_rz_m
            ]
            dr.polygon(p1 + p2[::-1], (40, 70, 96), ICE, 3)
            for ring in l.magnet_rings:
                points = [
                    (x + ring[f"z_{side}_m"] * k, y + sign * ring[f"r_{v}_{side}_m"] * k)
                    for side, v in [("a", "in"), ("b", "in"), ("b", "out"), ("a", "out")]
                ]
                dr.polygon(points, (37, 36, 40), COPPER, 3)
        for dx, dy in ((-70, -h // 2 + 12),):
            dr.line((x + dx - 8, y + dy, x + dx + 8, y + dy), LINE, 3)
            dr.line((x + dx, y + dy - 8, x + dx, y + dy + 8), LINE, 3)
    return im


def sheet(image, t, fields):
    # Bounded crop in source pixels. The initial punch out reveals the population.
    if fields:
        h = 520 + 1660 * out(t / 2.45) + 220 * t
        x = (image.width - h * W / H) * 0.58
        y = (image.height - h) * 0.44
    else:
        h = 1780 - 280 * out(t / 2) - 35 * t
        x = (image.width - h * W / H) * (0.18 + 0.145 * t)
        y = (image.height - h) * 0.56
    frame = image.resize((W, H), Image.Resampling.BILINEAR, box=(x, y, x + h * W / H, y + h))
    shade(frame, (0, 0, W, H), 590, 1530, 0.975)
    shade(frame, (0, 0, W, 270), 0, 270, 0.68, 1)
    shade(frame, (0, 820, W, 260), 260, 0, 0.68, 1)
    return frame
