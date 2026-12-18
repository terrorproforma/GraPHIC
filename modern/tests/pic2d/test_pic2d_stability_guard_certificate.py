"""The formal audit checks the Lean proof separately from this extraction."""
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from modern.scripts import certify_stability_guard as guard


def test_source_and_coefficients_are_pinned() -> None:
    source = guard.SOURCE.read_text(encoding="utf-8")
    guard.check_source(source)
    with pytest.raises(ValueError, match="calibration changed"):
        guard.check_source(source.replace("a * logits + b", "a * logits - b"))
    text = guard.LEAN.read_text(encoding="utf-8")
    guard.check_block(text)
    with pytest.raises(ValueError, match="pinned extraction"):
        guard.check_block(text.replace("9208675/", "9208676/"))
    with pytest.raises(ValueError, match="released weights"):
        guard.check_block(text, "unrelated")


def test_refuse_unpinned_checkpoint_before_deserialization(tmp_path: Path) -> None:
    archive = tmp_path / "guard.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(guard.MEMBER, bytes(351742))
    with pytest.raises(ValueError, match="pinned AI Twin"):
        guard.read_checkpoint(archive)


def test_norm_bound_rounds_up() -> None:
    for vector in ([0], [3, 4], [1, -1], [Fraction(-1, 7), Fraction(1, 3)]):
        upper = guard.norm_upper([Fraction(v) for v in vector])
        exact_sq = sum(v * v for v in vector)
        assert (upper - Fraction(1, 10**6)) ** 2 <= exact_sq <= upper**2


def test_hidden_box_includes_gamma_beta_and_bias() -> None:
    fold = {
        "net.5.weight": np.full(96, -1.0),
        "net.5.bias": np.zeros(96),
        "net.8.weight": np.zeros((32, 96)),
        "net.8.bias": np.zeros(32),
    }
    fold["net.5.bias"][5] = 1.0
    fold["net.8.weight"][0, 5] = -0.5
    fold["net.8.bias"][0] = -1.0
    assert Fraction(13, 2) <= guard.hidden_box(fold) < Fraction(651, 100)


@pytest.mark.skipif(
    not (guard.ROOT / "out/graphic-ai-twin-v3.zip").is_file(),
    reason="optional release weights unavailable",
)
def test_released_five_fold_guard() -> None:
    pytest.importorskip("torch")
    data = guard.read_checkpoint(guard.ROOT / "out/graphic-ai-twin-v3.zip")
    block, results = guard.extract(data)
    guard.check_block(guard.LEAN.read_text(encoding="utf-8"), block)
    assert len(results) == 5
    assert max(gain for gain, _ in results) <= Fraction(3538, 1000)
    assert max(bound for _, bound in results) < 9
