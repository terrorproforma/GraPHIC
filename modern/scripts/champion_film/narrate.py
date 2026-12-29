"""Offline narration. Each sentence is cached independently for retakes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "out/champions/documentary"
RATE = 24000
VOICE = "af_heart"
SPEED = 1.025
SPOKEN = {
    "GraPHIC": "Graphic",
    "PIC": "pick",
    "CUDA": "cooda",
    "GPU": "G P U",
    "CPU": "C P U",
    "H100": "H one hundred",
    "V100": "V one hundred",
    "A100": "Eigh one hundred",
    "Debye": "deh bye",
    "semi-implicit": "semmy implicit",
    "millinewtons": "milli newtons",
    "picoseconds": "pico seconds",
    "kilohertz": "kilo hertz",
    "microseconds": "micro seconds",
    "microsecond": "micro second",
    "multigrid": "multi grid",
    "MCC": "M C C",
    "timescales": "time scales",
    "3D": "three D",
    "centerline": "center line",
}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    (OUT / "audio").mkdir(exist_ok=True, parents=True)
    k = Kokoro(str(OUT / "tts/kokoro-v1.0.onnx"), str(OUT / "tts/voices-v1.0.bin"))
    scenes = []
    for line in (HERE / "story.txt").read_text().splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            chapter = line.split("|")[-1].strip()
            continue
        key, *chunks = [c.strip() for c in line.split("|")]
        clip = {"id": key, "chapter": chapter, "cues": []}
        scenes.append(clip)
        for sentence in chunks:
            spoken = sentence
            for word, value in SPOKEN.items():
                spoken = spoken.replace(word, value)
            uid = hashlib.sha256(f"{VOICE} {SPEED} {spoken}".encode()).hexdigest()[:16]
            path = OUT / "audio" / f"{key}_{uid}.wav"
            if not path.exists():
                a, rate = k.create(spoken, voice=VOICE, speed=SPEED, lang="en-us")
                assert rate == RATE and len(a) > RATE / 3 and np.isfinite(a).all()
                a = sosfilt(butter(2, 72, btype="highpass", fs=RATE, output="sos"), a)
                a[:144] *= np.linspace(0, 1, 144)
                a[-300:] *= np.linspace(1, 0, 300)
                # Smooth saturation keeps short phrases close in perceived level.
                a = 0.90 * np.tanh(a * 0.128 / max(0.006, np.sqrt(np.mean(a**2))) / 0.9)
                sf.write(path, a, rate, subtype="PCM_24")
            seconds = sf.info(path).duration
            clip["cues"].append({"text": sentence, "wav": path.name, "seconds": seconds})
            if seconds < 0.14 * len(spoken.split()) or seconds > 0.66 * len(spoken.split()) + 1:
                print("Review", sentence, seconds, flush=True)
        print(key, round(sum(c["seconds"] for c in clip["cues"]), 2), flush=True)
    (OUT / "audio/index.json").write_text(json.dumps(scenes, indent=2, ensure_ascii=False))
    print("Speech duration", sum(c["seconds"] for s in scenes for c in s["cues"]))


if __name__ == "__main__":
    main()
