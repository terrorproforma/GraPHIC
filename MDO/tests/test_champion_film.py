"""No GPU or live campaign files required for these display checks."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "modern/scripts/champion_film"))
pytest.importorskip("scipy")
pytest.importorskip("PIL")
from volume import check_trajectory, visible_nodes, volume_density


def test_cut_cell_centres_do_not_light_the_bore():
    layout = SimpleNamespace(wall_profile_rz_m=[(0, 0.0121), (0.05, 0.0121)])
    mask = np.ones((97, 129), bool)
    valid = visible_nodes(layout, mask)
    assert valid[24, 31] and not valid[25, 31] and valid[25, 69]
    density = np.ones((3, 97, 129), np.float32) * 1e16
    density[1:] *= 100
    baseline = volume_density(density, valid)
    density[:, 25, 31] = 1e22
    result = volume_density(density, valid)
    np.testing.assert_array_equal(result, baseline)
    np.testing.assert_allclose(result[0, valid], 16, atol=1e-5)
    np.testing.assert_allclose(result[-1, valid], 18, atol=1e-5)


def test_reject_trajectory_from_a_different_capture():
    steps = np.array([0, 4000, 6000])
    times = steps * 8e-6
    extrema = np.array([[0, 0], [-10, 100.0049], [0, 350.002]])
    trace = [
        {"step": 4000, "t_us": 0.032, "phi_min_v": -10, "phi_max_v": 100},
        {"step": 6000, "t_us": 0.048, "phi_min_v": 0, "phi_max_v": 350},
    ]
    check_trajectory(steps, times, extrema, trace)
    with pytest.raises(ValueError, match="Incomplete"):
        check_trajectory(steps, times, extrema, trace[:1])
    trace[0]["phi_max_v"] = 101
    with pytest.raises(ValueError, match="Potential"):
        check_trajectory(steps, times, extrema, trace)


def test_documentary_captions_and_chapters_follow_the_edit(tmp_path, monkeypatch):
    import json
    import re

    import documentary

    monkeypatch.setattr(documentary, "BASE", tmp_path)
    monkeypatch.setattr(documentary, "DEST", tmp_path)
    scenes = documentary.timeline(draft=True)
    assert len({s["id"] for s in scenes}) == len(scenes)
    assert [s["number"] for s in scenes if s["fresh"]] == list(range(1, 9))
    for s in scenes:
        c = s["cues"][-1]
        assert c["at"] + c["seconds"] + 0.1 < s["frames"] / documentary.FPS
    documentary.metadata(scenes)
    assert json.loads((tmp_path / "timeline.json").read_text()) == scenes
    chapters = (tmp_path / "chapters.ffmeta").read_text()
    starts = [int(x) for x in re.findall(r"^START=(\d+)", chapters, re.MULTILINE)]
    ends = [int(x) for x in re.findall(r"^END=(\d+)", chapters, re.MULTILINE)]
    assert starts == [0, *ends[:-1]]
    assert ends[-1] == round(sum(s["frames"] for s in scenes) * 1000 / documentary.FPS)
    cards = next(tmp_path.glob("*.srt")).read_text().strip().split("\n\n")
    words = []
    previous = "00:00:00,000"
    for ix, card in enumerate(cards, 1):
        number, span, *lines = card.splitlines()
        begin, end = span.split(" --> ")
        assert int(number) == ix
        assert previous <= begin < end
        assert 1 <= len(lines) <= 2
        assert all(len(line) <= 42 for line in lines)
        words.extend(lines)
        previous = end
    assert " ".join(words) == " ".join(c["text"] for s in scenes for c in s["cues"])


def test_documentary_rejects_an_outdated_mix(tmp_path, monkeypatch):
    import wave

    import documentary

    monkeypatch.setattr(documentary, "BASE", tmp_path)
    with wave.open(str(tmp_path / "mix.wav"), "wb") as mix:
        mix.setparams((2, 2, 48000, 0, "NONE", ""))
        mix.writeframes(bytes(48000 * 4))
    with pytest.raises(ValueError, match="Mix and edit"):
        documentary.mux([{"frames": 2 * documentary.FPS, "id": "test"}])
