"""Bind the five Lean guard readouts to the released Studio stability classifier.

Without --bundle, verify the pinned inference source and committed coefficient
block offline. With --bundle, re-extract float32 coefficients as exact fractions
and check the hidden-box premise by a separate norm calculation. The extraction
and norm calculation are trusted Python, not Lean proofs of PyTorch semantics.
Run 'lake build' in modern/formal to check the mathematical certificate.
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import hashlib
import io
from math import isqrt
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "MDO/scripts/train_stability_classifier.py"
LEAN = ROOT / "modern/formal/GraPHICFormal/StabilityGuard.lean"
MEMBER = "surrogate_s4a_clean_log10_ft/stability_classifier.pt"
CHECKPOINT_SHA = "1aa27d11aee91e5893333b3be589fef928ce21ecfc8557ec832928ac31a0281a"
BLOCK_SHA = "d719a69bf54321ccb47b7e006d2100bfbf30b65227334233b8c14f239a672011"
SOURCE_SHA = {
    "StabilityMLP": "f35b6cdae7087d2117572b2fd8fd79bdb2bc74b5cb8c2abb98058f2b89b0dd43",
    "predict_stability": "1316f99e3d004baeccfc230d7a831ec8b6b8ad8bdb48a3b094340ce022a9e7a8",
}
BEGIN = "-- BEGIN released guard coefficients\n"
END = "-- END released guard coefficients\n"


def check_source(source: str) -> None:
    pieces = [
        (node.name, ast.get_source_segment(source, node))
        for node in ast.parse(source).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in SOURCE_SHA
    ]
    if len(pieces) != len(SOURCE_SHA) or {
        name: hashlib.sha256(code.encode()).hexdigest() for name, code in pieces
    } != SOURCE_SHA:
        raise ValueError("Guard architecture or calibration changed. Re-audit the certificate.")


def read_checkpoint(bundle: Path) -> bytes:
    if bundle.is_dir():
        data = (bundle / MEMBER).read_bytes()
    else:
        with zipfile.ZipFile(bundle) as archive:
            if archive.namelist().count(MEMBER) != 1:
                raise ValueError("Expected exactly one stability classifier")
            if archive.getinfo(MEMBER).file_size != 351742:
                raise ValueError("Unexpected classifier size")
            data = archive.read(MEMBER)
    if hashlib.sha256(data).hexdigest() != CHECKPOINT_SHA:
        raise ValueError("Classifier differs from the pinned AI Twin v3 release")
    return data


def norm_upper(values: list[Fraction]) -> Fraction:
    """Upper rational enclosure of the Euclidean norm with error ≤ 1e-6."""
    sq = sum((v * v for v in values), Fraction())
    scale = 10**6
    n = isqrt(sq.numerator * scale**2 // sq.denominator)
    return Fraction(n + 1, scale)


def hidden_box(fold: dict) -> Fraction:
    """Sufficient bound in exact arithmetic, before the final affine layer.

    With nonnegative epsilon, the 96 centered coordinates of the second
    LayerNorm after variance normalization have norm <= sqrt(96) < 10.
    A componentwise SiLU cannot increase the vector norm. Twice apply the
    triangle inequality, using Cauchy-Schwarz for each row of net.8. This
    assumes well-defined normalization and eval mode (dropout disabled).
    """
    def vec(name: str) -> list[Fraction]:
        return [Fraction(v) for v in fold[name].tolist()]

    gamma = vec("net.5.weight")
    beta = vec("net.5.bias")
    weights = fold["net.8.weight"].tolist()
    bias = vec("net.8.bias")
    if (len(gamma) != 96 or len(beta) != 96 or len(weights) != 32 or
            len(bias) != 32 or any(len(row) != 96 for row in weights)):
        raise ValueError("Unexpected LayerNorm or penultimate layer shape")
    radius = 10 * max(map(abs, gamma)) + norm_upper(beta)
    return max(
        norm_upper([Fraction(x) for x in row]) * radius + abs(b)
        for row, b in zip(weights, bias)
    )


def extract(data: bytes) -> tuple[str, list[tuple[Fraction, Fraction]]]:
    import torch

    checkpoint = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    if checkpoint["in_dim"] != 38 or len(checkpoint["folds"]) != 5:
        raise ValueError("Expected a five-fold 38-feature guard")
    rows = []
    results = []
    for fold in checkpoint["folds"]:
        if tuple(fold["net.10.weight"].shape) != (1, 32):
            raise ValueError("Unexpected readout width")
        ws = [Fraction(v) for v in fold["net.10.weight"][0].tolist()]
        bias, a, b = (Fraction(fold[k].item()) for k in ("net.10.bias", "_cal_a", "_cal_b"))
        box = hidden_box(fold)
        if box > 9:
            raise ValueError("LayerNorm estimate exceeds the certified box")
        results.append((abs(a) * sum(map(abs, ws)), box))
        lines = [", ".join(map(str, ws[i:i + 4])) for i in range(0, len(ws), 4)]
        rows.append("  ⟨[\n    " + ",\n    ".join(lines) + f"],\n    {bias}, {a}, {b}⟩")
    block = f"-- checkpoint SHA-256 {CHECKPOINT_SHA}\ndef folds : List Readout := [\n"
    return block + ",\n".join(rows) + "]\n", results


def check_block(text: str, extracted: str | None = None) -> None:
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise ValueError("Missing or duplicate certificate delimiters")
    block = text.split(BEGIN)[1].split(END)[0]
    if hashlib.sha256(block.encode()).hexdigest() != BLOCK_SHA:
        raise ValueError("Committed Lean coefficients differ from the pinned extraction")
    if extracted is not None and block != extracted:
        raise ValueError("Lean coefficients differ from the released weights")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help="AI Twin v3 zip or extracted directory")
    args = parser.parse_args()
    check_source(SOURCE.read_text(encoding="utf-8"))
    text = LEAN.read_text(encoding="utf-8")
    if args.bundle:
        block, results = extract(read_checkpoint(args.bundle))
        check_block(text, block)
        for i, (gain, radius) in enumerate(results, start=1):
            print(
                f"Fold {i}  calibrated L1 gain {float(gain):.8f}  "
                f"hidden radius bound {float(radius):.6f} (rounded)"
            )
        print("All five classifier readouts and calibration constants match the release.")
    else:
        check_block(text)
        print("Pinned source and coefficient block match. Supply --bundle to recheck weights.")


if __name__ == "__main__":
    main()
