"""Original 120 BPM stereo score. One bar per two seconds, 30 bars in total."""

from functools import lru_cache

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000
TAU = 2 * np.pi


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12.0)


@lru_cache(80)
def times(seconds):
    return np.arange(round(seconds * SR)) / SR


def filt(x, freq, kind="lowpass", n=2):
    return sosfilt(butter(n, freq, btype=kind, fs=SR, output="sos"), x, axis=0)


def score(path, traces):
    mix = np.zeros((SR * 60, 2), np.float64)
    bus = np.zeros_like(mix)
    rng = np.random.default_rng(91105)

    def add(start, signal, level=1, pan=0, send=0.0):
        j = round(start * SR)
        i = max(0, -j)
        last = min(len(signal), len(mix) - j)
        if last <= i:
            return
        x = signal[i:last]
        if x.ndim == 1:
            x = x[:, None]
        a = x * (level * np.sqrt([1.0 - pan, 1.0 + pan]))
        mix[j + i : j + last] += a
        if send:
            bus[j + i : j + last] += a * send

    def noise(t, band):
        a = filt(rng.standard_normal(len(t)), band, "bandpass")
        return a / (a.std() + 1.0e-9)

    def boom(start, strength):
        t = times(3)
        low = np.sin(TAU * (36.71 * t + 4 * (1 - np.exp(-19 * t))))
        body = np.tanh(1.9 * low) * np.exp(-1.9 * t)
        splash = noise(t, (100, 3300)) * np.exp(-3.7 * t) * 0.12
        add(start, (body + splash) * np.minimum(1.0, t * 290), strength, 0, 0.29)
        add(start, noise(t, (3700, 13200)) * 0.038 * np.exp(-2.4 * t), strength, 0.38, 0.7)

    def lift(end, length, level):
        t = times(length)
        u = t / length
        for pan in (-0.75, 0.75):
            air = noise(t, (150, 1100)) * 0.32 + noise(t, (1400, 11500)) * u**3 * 0.18
            add(end - length, air * u**3 * (1.0 - np.exp(-90 * (length - t))), level, pan, 0.35)
        add(end - length, np.sin(TAU * (60 * t + 95 * t * t / length)) * u**6, level * 0.16, 0, 0.5)

    def ping(start, note, lev, pan=0):
        t = times(1.65)
        p = TAU * hz(note) * t
        sig = (
            np.sin(p + 0.9 * np.sin(2.002 * p) * np.exp(-17 * t))
            + 0.25 * np.sin(p * 2.006)
            + 0.09 * np.sin(p * 3.01)
        )
        add(start, sig * (1.0 - np.exp(-480 * t)) * np.exp(-4.7 * t), lev, pan, 0.84)
        add(start + 0.375, sig * np.exp(-6 * t), lev * 0.26, -pan, 0.5)

    def chord(start, notes, duration, gain, cut):
        t = times(duration + 0.72)
        env = np.minimum(1.0, t / 0.45) * np.minimum(1.0, (t[-1] - t) / 0.78)
        for j, pitch in enumerate(notes):
            f = hz(pitch)
            for pan in (-0.81, 0.81):
                phase = (
                    TAU * f * (1.0 + pan * 0.0023) * t
                    + 0.18 * np.sin(2.1 * t + j)
                    + rng.uniform(0.0, TAU)
                )
                a = sum(np.sin(h * phase) / h for h in range(1, 9))
                add(
                    start, filt(a * env, cut) * (0.82 + 0.18 * np.sin(t * 3.0 - j)), gain, pan, 0.53
                )

    def bass(start, note, duration, gain):
        t = times(duration)
        p = TAU * hz(note) * t
        env = (1 - np.exp(-90 * t)) * np.minimum(1.0, (t[-1] - t) / 0.09)
        a = np.tanh(
            1.15 * np.sin(p)
            + 0.53 * np.sin(2 * p)
            + 0.29 * np.sin(3 * p)
            + 0.16 * np.sin(7 * p) * np.exp(-22 * t)
        )
        add(start, env * a, gain)

    def kick(start, gain):
        t = times(0.55)
        phase = TAU * (48 * t + 3.2 * (1.0 - np.exp(-39 * t)))
        a = np.tanh(1.55 * np.sin(phase)) * np.exp(-9.2 * t)
        add(start, a + 0.22 * noise(t, (320, 6400)) * np.exp(-240 * t), gain)

    def snare(start, gain):
        t = times(0.35)
        body = 0.75 * np.sin(TAU * (175 * t + 1 - np.exp(-61 * t))) * np.exp(-20 * t)
        tail = noise(t, (820, 7900)) * np.exp(-16 * t) * 0.44
        add(start, (body + tail) * np.minimum(1.0, t * 1500), gain, 0, 0.51)

    def hat(start, gain, pan, duration):
        t = times(duration)
        a = noise(t, (5800, 14900)) * np.exp(-6 * t / duration)
        add(start, a * np.minimum(t * 2000, 1.0), gain, pan, 0.14)

    # A low turbine swell opens out into a five-note ostinato. D minor, Bb, F, C.
    harm = {
        "d": (26, (50, 57, 60, 65, 76)),
        "b": (34, (46, 53, 57, 62, 72)),
        "f": (29, (53, 57, 60, 67, 76)),
        "c": (36, (48, 55, 62, 64, 76)),
        "g": (31, (43, 50, 58, 62, 69)),
        "a": (33, (45, 52, 58, 61, 69)),
    }
    bars = "ddad bbff ccdd bbff caag ddbb ffcc dd".replace(" ", "")
    assert len(bars) == 30
    for i, s in enumerate(bars):
        start = 2 * i
        root, notes = harm[s]
        high = 10 <= start < 33 or 40 <= start < 54
        chord(start, notes, 2, 0.026 if high else 0.021, 3000 if high else 1050)
        if start < 4 or 34 <= start < 40 or start >= 54:
            bass(start, root, 1.98, 0.18)
        else:
            for j in range(8):
                if start == 32 and j >= 5:
                    break
                bass(
                    start + 0.25 * j + 0.033,
                    root + (12 if j in (3, 6) else 0),
                    0.227,
                    0.175 if high else 0.115,
                )
        if 5 < start < 34 or 39 < start < 54:
            for j in range(4):
                pulse = start + j * 0.5
                if pulse >= 33.25 and pulse < 40:
                    break
                if start >= 10 or not j % 2:
                    kick(pulse, 0.48 if high else 0.35)
                if j % 2:
                    snare(pulse, 0.205 if high else 0.13)
                if start >= 10:
                    hat(pulse + 0.25, 0.062, 0.32, 0.163)
                    hat(pulse + 0.125, 0.023, -0.45, 0.067)
                    if j in (1, 3):
                        hat(pulse + 0.375, 0.037, -0.18, 0.086)
            for j, degree in enumerate([1, 2, 3, 2, 1, 4, 3, 2]):
                if start == 32 and j >= 5:
                    break
                pitch = notes[degree] + (12 if degree < 4 else 0)
                ping(start + j * 0.25, pitch, 0.078 if high else 0.05, 0.6 * np.sin(i + j * 1.3))
    for when, pitch in [
        (1, 74),
        (2, 69),
        (3, 65),
        (4.5, 64),
        (6, 62),
        (7.5, 69),
        (8, 72),
        (9, 74),
        (18, 77),
        (19, 76),
        (20, 74),
        (21, 69),
        (22, 74),
        (25, 77),
        (26, 81),
        (28, 79),
        (30, 76),
        (31.5, 74),
        (34, 70),
        (34.5, 69),
        (35, 74),
        (38, 76),
        (39, 79),
        (40, 81),
        (41.5, 79),
        (42, 77),
        (43, 76),
        (44, 74),
        (45, 77),
        (46, 81),
        (47.5, 79),
        (48, 84),
        (49, 81),
        (50, 79),
        (51.5, 76),
        (52, 74),
        (54, 74),
        (55.5, 69),
        (56, 62),
    ]:
        ping(when, pitch, 0.127, 0.25 * np.sin(when))
    for end, length, gain in [
        (1, 1, 0.51),
        (6, 2.5, 0.77),
        (10, 1.5, 0.44),
        (14, 1, 0.33),
        (18, 1.6, 0.61),
        (22, 2, 0.55),
        (33.65, 3.55, 0.69),
        (40, 3.4, 0.61),
        (48, 2.5, 0.62),
        (54, 1.7, 0.55),
    ]:
        lift(end, length, gain)
    for when, level in [
        (0, 0.59),
        (3.1, 0.39),
        (6, 0.55),
        (10, 0.3),
        (14, 0.26),
        (18, 0.33),
        (22, 0.41),
        (34, 0.56),
        (40, 0.34),
        (48, 0.48),
        (54, 0.52),
    ]:
        boom(when, level)

    # Map the three replays' actual beam-current envelopes to three stereo
    # bands of filtered noise. These are sonifications, not recorded sound.
    for j, d in enumerate(traces):
        t = times(12.0)
        current = np.interp(
            t * 15 / 12, [r["t_us"] for r in d.trace], [r["beam_current_a"] for r in d.trace]
        )
        e = np.sqrt(current / current.max()) * np.minimum((t[-1] - t) * 10, 1.0)
        add(
            22,
            noise(t, [(130, 450), (460, 1300), (1700, 6200)][j]) * e,
            0.067,
            (-0.75, 0, 0.75)[j],
            0.24,
        )
    for start, length, level in [(0, 3, 0.096), (48, 5, 0.047)]:
        t = times(length)
        for pan in [-0.55, 0.55]:
            add(
                start,
                (noise(t, (70, 840)) + 0.24 * noise(t, (1200, 10000))) * np.exp(-1.42 * t),
                level,
                pan,
                0.15,
            )

    # Decorrelated early reflections and a band-limited diffuse tail.
    t = times(2.65)
    for j in range(2):
        impulse = filt(rng.normal(size=len(t)), [210, 6200], "bandpass") * np.exp(-2.68 * t)
        impulse[t < 0.03] = 0.0
        impulse /= np.linalg.norm(impulse)
        mix[:, j] += fftconvolve(bus[:, j], impulse)[: len(mix)] * 0.41
    mix = filt(mix, 29, "highpass")
    mix *= np.minimum(1.0, np.arange(len(mix))[:, None] / 620)
    mix *= np.minimum(1.0, np.arange(len(mix))[::-1, None] / (SR * 2.3))
    mix = np.tanh(mix * 0.94)
    wavfile.write(path, SR, (mix * (28000 / np.abs(mix).max())).astype("int16"))
