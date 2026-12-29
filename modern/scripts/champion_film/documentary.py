"""Render the narrated research film from local study data, in 24 fps chapters."""

from __future__ import annotations

import argparse
import json
import subprocess
import textwrap

from layout import (
    ASH,
    BG,
    COPPER,
    ICE,
    INK,
    LINE,
    H,
    W,
    ease,
    fade,
    label,
    mark,
    out,
    rule,
    sat,
    shade,
    text,
)
from PIL import Image, ImageDraw
from volume import HERE, OUT

BASE = OUT / "documentary"
DEST = BASE / "release"
FILM = "GraPHIC_From_Particles_to_Propulsion"
FPS = 24


def timeline(draft=False):
    idx = [] if draft else json.loads((BASE / "audio/index.json").read_text())
    lookup = {d["id"]: d for d in idx}
    scenes = []
    current = 0
    for line in (HERE / "story.txt").read_text().splitlines():
        if not line:
            continue
        if line.startswith("#"):
            title = line.split("|")[1].strip()
            num = int(line.split()[1])
            fresh = True
            continue
        key, *sentences = [a.strip() for a in line.split("|")]
        cues = lookup.get(key, {}).get("cues", [])
        if not draft:
            assert [c["text"] for c in cues] == sentences, key
        else:
            cues = [{"text": s, "seconds": len(s.split()) * 0.36} for s in sentences]
        start = 2.8 if fresh and num > 1 else 0.9 if fresh else 0.19
        for j, c in enumerate(cues):
            c["at"] = round(start, 4)
            start += c["seconds"] + 0.16
        length = round((start + 0.16 + (3.7 if key == "close" else 0)) * FPS)
        scenes.append(
            {
                "id": key,
                "title": title,
                "number": num,
                "fresh": fresh,
                "frames": length,
                "frame": current,
                "cues": cues,
            }
        )
        current += length
        fresh = False
    return scenes


def clock(t, sub=False):
    ms = round(t * 1000)
    if sub:
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}"


def metadata(scenes):
    subs = []
    md = [
        "# GraPHIC · From particles to propulsion",
        "",
        "Narration and chapter guide. Times refer to the widescreen research film.",
        "",
    ]
    ff = [
        ";FFMETADATA1",
        "title=GraPHIC | From particles to propulsion",
        "artist=GraPHIC",
        "comment=Research overview. Simulation results. Synthetic narration.",
    ]
    chapters = [s for s in scenes if s["fresh"]]
    length = sum(s["frames"] for s in scenes) / FPS
    for j, s in enumerate(chapters):
        stop = chapters[j + 1]["frame"] / FPS if j + 1 < len(chapters) else length
        ff.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={round(s['frame'] / FPS * 1000)}",
                f"END={round(stop * 1000)}",
                "title=" + s["title"],
            ]
        )
    for s in scenes:
        t = s["frame"] / FPS
        if s["fresh"]:
            md.extend(["## " + clock(t) + "  " + s["title"], ""])
        md.extend([" ".join(c["text"] for c in s["cues"]), ""])
        for c in s["cues"]:
            lines = textwrap.wrap(c["text"], 41, break_long_words=False, break_on_hyphens=False)
            pieces = [lines[i : i + 2] for i in range(0, len(lines), 2)]
            # Rebalance three-line sentences so the final subtitle isn't a lone word.
            if len(lines) == 3:
                words = c["text"].split()
                ix = min(
                    range(1, len(words)),
                    key=lambda i: abs(len(" ".join(words[:i])) - len(c["text"]) / 2),
                )
                pieces = [
                    textwrap.wrap(" ".join(group), 42, break_on_hyphens=False)
                    for group in (words[:ix], words[ix:])
                ]
            weights = [len(" ".join(p)) for p in pieces]
            offset = t + c["at"]
            for p, n in zip(pieces, weights):
                end = offset + (c["seconds"] + 0.1) * n / sum(weights)
                subs.append(
                    str(len(subs) + 1)
                    + "\n"
                    + clock(offset, True)
                    + " --> "
                    + clock(end, True)
                    + "\n"
                    + "\n".join(p)
                )
                offset = end
    (DEST / (FILM + ".en.srt")).write_text("\n\n".join(subs) + "\n")
    (DEST / "Transcript.md").write_text("\n".join(md))
    (BASE / "chapters.ffmeta").write_text("\n".join(ff) + "\n")
    (BASE / "timeline.json").write_text(json.dumps(scenes, indent=1, ensure_ascii=False))
    print(len(scenes), "shots", clock(length), round(length, 3), flush=True)


def decorate(im, s, t, total):
    name = s["id"]
    if name not in ("race", "opening", "title", "wear", "winner", "close") and (
        not s["fresh"] or t >= 2.65
    ):
        mark(im, 83, 76, 0.75, ICE)
        text(im, 134, 87, "GraPHIC", 33, "Bold")
        label(im, 1830, 86, f"{s['number']:02d}    /    {s['title'].upper()}", ASH, 24, anchor="rs")
        rule(im, 85, 124, 1834, 124, LINE, 1)
        rule(
            im,
            85,
            124,
            85 + 1749 * sat((t - s["cues"][0]["at"]) / max(total - s["cues"][0]["at"], 1)),
            124,
            ICE,
            2,
        )
    if name == "close":
        return fade(im, ease((total - t) / 1.1))
    return im


def chapter_card(studio, scene, t):
    # Each chapter opens on a different close-up of the resolved hardware.
    n = scene["number"]
    design, yaw, roll, cut, spread, plume = [
        ("05", 20, -32, 0, 0, 0.98),
        ("06", 64, 21, 44, 2, 0.0),
        ("05", 31, -20, 0, 12, 0.0),
        ("11", 18, 43, 2, 0, 0.56),
        ("11", 51, -19, 39, 0, 0.08),
        ("05", 32, 21, 0, 5, 0.0),
        ("05", 50, -27, 37, 0, 0.63),
    ][n - 2]
    u = t / 2.65
    card = studio.cam.shot(
        studio.ds[design],
        yaw=yaw + 17 * u,
        pitch=7 + 4 * u,
        roll=roll + 11 * u,
        z=34,
        x=0.52,
        y=0.0,
        distance=227,
        size=57 + 14 * u,
        cut=cut,
        spread=spread,
        energy=plume,
        light=0.52,
    )
    shade(card, (0, 0, 1850, 1080), 572, 1848, 1)
    mark(card, 94, 425, 1.05, COPPER)
    label(card, 164, 436, f"GraPHIC    /    {n:02d}", ICE, 32)
    text(card, 83, 603 + 30 * (1 - out(t / 0.65)), scene["title"], 99, "Semibold", INK)
    rule(card, 95, 701, 95 + 830 * ease(t / 2.13), 701, COPPER, 4)
    return fade(card, ease(t / 0.29))


def render(scene, idx, studio):
    t = idx / FPS
    total = scene["frames"] / FPS
    adv = scene["cues"][0]["at"]
    prog = sat((t - adv) / max(0.1, total - adv - 0.31))
    if scene["fresh"] and scene["number"] > 1 and t < 2.65:
        card = chapter_card(studio, scene, t)
        if t < 2.08:
            return card
        # Dip through black to keep the two sets of titles separated.
        if t < 2.36:
            return fade(card, 1 - ease((t - 2.08) / 0.28))
        return fade(studio.make(scene, t, prog), ease((t - 2.36) / 0.29))
    im = studio.make(scene, t, prog)
    return decorate(im, scene, t, total)


def encode(s, studio):
    dst = BASE / "shots" / (s["id"] + ".mp4")
    tmp = dst.with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-threads",
        "6",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-g",
        "48",
        "-video_track_timescale",
        "24000",
        str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        try:
            for i in range(s["frames"]):
                im = render(s, i, studio)
                if im.size != (W, H) or im.mode != "RGB":
                    raise ValueError(s["id"])
                ff.stdin.write(im.tobytes())
        finally:
            ff.stdin.close()
        if ff.wait():
            raise RuntimeError(s["id"])
    tmp.replace(dst)
    print(s["id"], s["frames"], dst.stat().st_size, flush=True)


def mux(scenes):
    import wave

    with wave.open(str(BASE / "mix.wav")) as mix:
        duration = mix.getnframes() / mix.getframerate()
        if abs(duration - sum(s["frames"] for s in scenes) / FPS) > 0.001:
            raise ValueError("Mix and edit differ in length. Rebuild the audio before exporting.")
    files = [BASE / "shots" / (s["id"] + ".mp4") for s in scenes]
    for f, s in zip(files, scenes):
        n = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "csv=p=0",
                str(f),
            ]
        )
        assert int(n) == s["frames"], (f, n)
    (BASE / "concat.txt").write_text("".join(f"file 'shots/{f.name}'\n" for f in files))
    out = DEST / (FILM + ".mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(BASE / "concat.txt"),
            "-i",
            str(BASE / "mix.wav"),
            "-i",
            str(DEST / (FILM + ".en.srt")),
            "-i",
            str(BASE / "chapters.ffmeta"),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:s",
            "-map_metadata",
            "3",
            "-map_chapters",
            "3",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-c:s",
            "mov_text",
            "-metadata:s:s:0",
            "language=eng",
            "-metadata:s:a:0",
            "language=eng",
            "-disposition:s:0",
            "0",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["time", "render", "draft", "sample", "mux"])
    p.add_argument("keys", nargs="*")
    p.add_argument("--fraction", type=float, default=0.73)
    a = p.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    (BASE / "shots").mkdir(exist_ok=True)
    scenes = timeline(a.action == "draft")
    if a.action != "draft":
        metadata(scenes)
    if a.action == "time":
        return
    if a.action == "mux":
        return mux(scenes)
    from science import Studio

    studio = Studio()
    selection = [s for s in scenes if not a.keys or s["id"] in a.keys]
    if a.keys and set(a.keys) - {s["id"] for s in selection}:
        p.error("Unknown scene name")
    if a.action == "render":
        for s in selection:
            encode(s, studio)
        return
    for n in range(0, len(selection), 12):
        canvas = Image.new("RGB", (3 * 472, 4 * 282), BG)
        for i, s in enumerate(selection[n : n + 12]):
            j = int(a.fraction * s["frames"])
            pic = render(s, j, studio)
            pic.save(BASE / (s["id"] + ".jpg"), quality=93)
            x, y = (i % 3) * 472, i // 3 * 282
            canvas.paste(pic.resize((468, 263)), (x, y))
            ImageDraw.Draw(canvas).text((x + 5, y + 263), s["id"], fill=ICE)
        canvas.save(BASE / f"sheet{n // 12}.jpg", quality=94)


if __name__ == "__main__":
    main()
