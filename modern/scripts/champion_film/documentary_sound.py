"""Narrator edit, 48 kHz stereo score and final loudness pass."""

import argparse
import json
import subprocess

import numpy as np
from documentary import BASE, FPS
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

SR = 48000
TAU = 2 * np.pi


def hp(a, freq, kind="highpass"):
    return sosfilt(butter(2, freq, fs=SR, btype=kind, output="sos"), a, axis=0).astype("f")


def narrator(scenes, n):
    x = np.zeros(n // 2, "f")
    for s in scenes:
        for c in s["cues"]:
            rate, a = wavfile.read(BASE / "audio" / c["wav"])
            assert rate == 24000 and a.dtype == np.int32
            i = round((s["frame"] / FPS + c["at"]) * rate)
            assert not x[i : i + len(a)].any()
            x[i : i + len(a)] = a.astype("f") / 2147483648
    wavfile.write(BASE / "narration.wav", 24000, np.int16(32760 * x))
    return x


def score(scenes, n):
    # Phase-continuous sustained parts, hand-voiced chords and a five-note bell motif.
    rng = np.random.default_rng(110605)
    backing = np.zeros((n, 2), "f")

    def add(at, sound, level=1, pan=0):
        i = round(at * SR)
        if i >= n:
            return
        m = min(len(sound), n - i)
        if m <= 0:
            return
        backing[i : i + m, 0] += sound[:m] * (1 - pan) ** 0.5 * level
        backing[i : i + m, 1] += sound[:m] * (1 + pan) ** 0.5 * level

    def seconds(d):
        return np.arange(round(d * SR)) / SR

    def freq(key):
        return 440 * 2 ** ((key - 69) / 12)

    def bell(at, num, amp, pan):
        t = seconds(2.9)
        f = freq(num)
        a = np.sin(
            TAU * f * t + 0.24 * np.sin(TAU * 2.003 * f * t) * np.exp(-11 * t)
        ) + 0.17 * np.sin(TAU * 2.006 * f * t)
        a *= np.exp(-2.8 * t) * (1 - np.exp(-48 * t))
        add(at, a, amp, pan)
        add(at + 0.387, a, amp * 0.28, -pan)
        add(at + 0.788, a, amp * 0.11, pan)

    def impact(at, amp):
        t = seconds(4.7)
        a = np.sin(TAU * (46.25 * t + 3 * (1 - np.exp(-23 * t))))
        a += 0.15 * hp(rng.standard_normal(len(t)), (110, 970), "bandpass")
        add(at, a * np.exp(-1.6 * t) * (1 - np.exp(-150 * t)), amp)

    def air(end, gain):
        t = seconds(2.4)
        for pan in [-0.8, 0.8]:
            a = hp(rng.standard_normal(len(t)), (220, 3400), "bandpass")
            a *= np.sin(np.pi * t / t[-1]) ** 2
            add(end - 2.4, a, gain, pan)

    chords = [
        (38, 45, 53, 60, 64),
        (34, 41, 53, 57, 62),
        (29, 41, 48, 57, 60),
        (36, 43, 52, 55, 62),
        (31, 43, 50, 58, 65),
        (33, 45, 52, 58, 61),
    ]
    orders = [
        [0, 1, 2, 3],
        [0, 0, 1, 4],
        [2, 3, 0, 1],
        [4, 1, 0, 3],
        [1, 2, 3, 0],
        [0, 1, 4, 5],
        [2, 3, 1, 0],
        [1, 3, 0, 0],
    ]
    chapters = [s for s in scenes if s["fresh"]]
    for j, s in enumerate(chapters):
        start = s["frame"] / FPS
        end = chapters[j + 1]["frame"] / FPS if j + 1 < len(chapters) else n / SR
        beat = 60 / [86, 92, 108, 95, 104, 98, 85, 82][j]
        impact(start, 0.33)
        if j:
            air(start + 0.1, 0.13)
        for i, at in enumerate(np.arange(start, end - 0.5, beat * 8)):
            root, *notes = chords[orders[j][i % 4]]
            t = seconds(min(end - at, 8 * beat) + 0.95)
            e = np.minimum(1, t / 1.05) * np.minimum(1, (t[-1] - t) / 1.12)
            for m, note in enumerate(notes):
                for pan in [-0.8, 0.8]:
                    w = TAU * freq(note) * (1 + 0.00195 * pan)
                    phase = w * t + 0.32 * np.sin(t * (1.1 + 0.08 * m)) + rng.uniform(0, TAU)
                    a = np.sin(phase) + 0.30 * np.sin(2 * phase) + 0.095 * np.sin(3 * phase)
                    add(at, a * e, 0.045, pan)
            add(at, np.sin(TAU * freq(root) * t) * e, 0.127)
            for k in range(8):
                pt = at + beat * k
                if pt > end - 0.28:
                    break
                if (k + i) % 3 == 0 or (j in (2, 5) and k % 2):
                    bell(pt, notes[[0, 2, 1, 3, 2, 1, 2, 3][k]] + 12, 0.083, 0.57 * np.cos(k * 1.2))
                if j in [1, 2, 3, 4, 5] and k % 2 == 0:
                    z = seconds(0.42)
                    add(
                        pt,
                        np.sin(TAU * (57 * z + 1.8 * (1 - np.exp(-29 * z)))) * np.exp(-12 * z),
                        0.16,
                    )
                    x = hp(rng.standard_normal(len(z)), 5800)
                    add(pt + beat * 0.5, x * np.exp(-39 * z), 0.021, 0.4 * (-1) ** i)
        for h, note in enumerate([74, 69, 65, 64, 62]):
            bell(start + h * 0.41, note, 0.118, (-1) ** h * 0.44)
    for s in scenes:
        if s["id"] in ("title", "hardware", "ab", "search", "spikes", "close", "winner"):
            at = s["frame"] / FPS
            air(at + 0.22, 0.072)
            impact(at, 0.15)
    return hp(backing, 30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice-only", action="store_true")
    args = parser.parse_args()
    scenes = json.loads((BASE / "timeline.json").read_text())
    n = sum(s["frames"] for s in scenes) * (SR // FPS)
    x = narrator(scenes, n)
    if args.voice_only:
        return
    b = score(scenes, n)
    # Duck the music around each line. Hold a little more space at chapter changes.
    v = resample_poly(x, 2, 1)
    envelope = np.ones(n // 480 + 1, "f")
    for s in scenes:
        for cue in s["cues"]:
            i = round(100 * (s["frame"] / FPS + cue["at"]))
            envelope[max(0, i - 14) : i + int(100 * cue["seconds"]) + 16] = 0
    from scipy.ndimage import gaussian_filter1d

    env = gaussian_filter1d(envelope, 16)
    levels = np.interp(np.arange(n) / 480, np.arange(len(env)), env)
    b *= 0.126 + 0.265 * levels[:, None]
    b[: SR // 8] *= np.linspace(0, 1, SR // 8)[:, None]
    b[-3 * SR :] *= np.linspace(1, 0, 3 * SR)[:, None]
    b += v[:, None]
    print("Peak before loudness pass", abs(b).max(), flush=True)
    wavfile.write(BASE / "rough.wav", SR, b)
    pre = ["ffmpeg", "-hide_banner", "-y", "-i", str(BASE / "rough.wav"), "-af"]
    norm = "loudnorm=I=-16:TP=-1.8:LRA=9"
    r = subprocess.run(
        pre + [norm + ":print_format=json", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    a, _ = json.JSONDecoder().raw_decode(r.stderr[r.stderr.rindex("{") :])
    print(a, flush=True)
    cfg = (
        norm
        + f":linear=true:measured_I={a['input_i']}:measured_TP={a['input_tp']}:measured_LRA={a['input_lra']}:measured_thresh={a['input_thresh']}:offset={a['target_offset']}"
    )
    subprocess.run(
        pre
        + [cfg, "-ar", str(SR), "-c:a", "pcm_s24le", "-loglevel", "error", str(BASE / "mix.wav")],
        check=True,
    )


if __name__ == "__main__":
    main()
