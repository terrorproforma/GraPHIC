#!/usr/bin/env python3
"""Render the 60 s GraPHIC film, GitHub copy, and uninterrupted PIC captures."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import vertical
from diagnostics import review
from film import ORDER, Film
from layout import FPS, H, W, ease, fade, lab_frame
from score import score
from volume import OUT, Camera, Design


def encode(path, seconds, render, wav=None, *, size=(W, H)):
    total = round(seconds * FPS)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{size[0]}x{size[1]}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
    ]
    if wav:
        cmd += ["-i", str(wav), "-c:a", "aac", "-b:a", "224k", "-ar", "48000"]
    cmd += [
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-color_primaries",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "medium",
        "-g",
        "60",
        "-movflags",
        "+faststart",
    ]
    start = time.monotonic()
    print(f"{path.name}: {total} frames", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        with subprocess.Popen(cmd + [str(target)], stdin=subprocess.PIPE) as ff:
            try:
                for i in range(total):
                    frame = render(i / FPS)
                    if frame.size != size or frame.mode != "RGB":
                        raise ValueError(f"Frame {i} has wrong size or mode")
                    ff.stdin.write(frame.tobytes())
                    if (i + 1) % 300 == 0:
                        print(
                            f"{i + 1}/{total} frames, {time.monotonic() - start:.1f} s", flush=True
                        )
            finally:
                ff.stdin.close()
            if ff.wait() != 0:
                raise RuntimeError("Encoding failed")
        target.replace(path)


def compact(master, path):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        for pass_id in (1, 2):
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(master),
                "-vf",
                "scale=-2:720:flags=lanczos",
                "-c:v",
                "libx264",
                "-b:v",
                "1140k",
                "-preset",
                "slow",
                "-pix_fmt",
                "yuv420p",
                "-pass",
                str(pass_id),
                "-passlogfile",
                str(Path(tmp) / "rate"),
            ]
            if pass_id == 1:
                cmd += ["-an", "-f", "null", "-"]
            else:
                cmd += [
                    "-c:a",
                    "aac",
                    "-b:a",
                    "112k",
                    "-movflags",
                    "+faststart",
                    str(Path(tmp) / path.name),
                ]
            subprocess.run(cmd, check=True)
        target = Path(tmp) / path.name
        if target.stat().st_size >= 10_000_000:
            raise ValueError(f"Copy is too large: {target.stat().st_size:,} bytes")
        target.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--captures",
        type=Path,
        required=True,
        help="Directory with the three movie NPZ files and corresponding result JSON files",
    )
    ap.add_argument("--output", type=Path, default=OUT / "release")
    ap.add_argument(
        "--only",
        choices=[
            "all",
            "trailer",
            "small",
            "compare",
            "05",
            "06",
            "11",
            "stills",
            "review",
            "vertical",
        ],
        default="all",
    )
    args = ap.parse_args()
    dst = args.output
    dst.mkdir(parents=True, exist_ok=True)
    if args.only in ORDER:
        design = Design(args.only, args.captures)
        camera = Camera(W, H)
        encode(
            dst / f"GraPHIC_Design_{args.only}_Startup.mp4",
            18,
            lambda t: lab_frame(camera, design, t),
        )
        return
    if args.only == "review":
        review(encode, [Design(k, args.captures) for k in ORDER], args.captures, dst)
        return
    film = Film(args.captures)
    master = dst / "GraPHIC_First_Light.mp4"
    if args.only in ("all", "trailer", "vertical"):
        with tempfile.TemporaryDirectory(dir=dst) as tmp:
            wav = Path(tmp) / "score.wav"
            score(wav, [film.ds[k] for k in ORDER])
            if args.only in ("all", "trailer"):
                encode(master, film.duration, film.frame, wav)
            if args.only in ("all", "vertical"):
                short = Path(tmp) / "vertical.wav"
                vertical.edit_score(wav, short)
                encode(
                    dst / "GraPHIC_First_Light_Vertical.mp4",
                    30,
                    lambda t: vertical.frame(film, t),
                    short,
                    size=vertical.SIZE,
                )
    if args.only in ("all", "small"):
        compact(master, dst / "GraPHIC_First_Light_GitHub.mp4")
    if args.only in ("all", "compare"):
        encode(
            dst / "GraPHIC_Three_Startups.mp4",
            18,
            lambda t: fade(film.comparison(t, standalone=True), ease((18 - t) / 0.32)),
        )
    if args.only == "all":
        review(encode, film.ds.values(), args.captures, dst)
        for k in ORDER:
            encode(
                dst / f"GraPHIC_Design_{k}_Startup.mp4",
                18,
                lambda t, key=k: lab_frame(film.cam, film.ds[key], t),
            )
    if args.only in ("all", "stills"):
        film.frame(51.5).save(dst / "GraPHIC_First_Light.png")
        film.frame(33.9).save(dst / "GraPHIC_Three_Startups.png")


if __name__ == "__main__":
    main()
