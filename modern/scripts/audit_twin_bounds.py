"""Check source correspondence of GraPHICFormal.TwinBounds, separately from Lean.

No model execution or network access. Run from a checkout, also running lake build
in modern/formal to check the proofs. --bundle accepts the public zip or its
installed directory. --emit prints the derivation to review after loader edits.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import zipfile
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOADER = ROOT / "surrogate-models/graphic_foundation_loader.py"
STUDIO = ROOT / "modern/src/cft_revival/studio/server.py"
LEAN = ROOT / "modern/formal/GraPHICFormal/TwinBounds.lean"
START, END = "-- BEGIN extracted head", "-- END extracted head"

# The log transforms are outside the rational compiler. Pin both independent
# implementations so an edit requires an explicit review of the assumptions.
PREDICTION_SHA = {
    "Stage4AV3Ensemble.predict_tensors": "6ae9d750914bff7e30997da7a77daa7e7b037f4a1ad554584b1a1c97f28a011b",
    "_SurrogateService.predict": "8936a9bfbd822c2e26b10a086b10db6c29b8ffb2624c9d596d98e3643165883c",
}

# Digests from the published ai-twin-v3 archive, independent of local checksums.json.
ARCHIVE_SHA = "f06788093ccf15d53d98f1c159cdaf850f0592aa2efaff40883edc61dbe1d4af"
FT = "surrogate_s4a_clean_log10_ft/"
SCRATCH = "surrogate_s4a_clean_log10_scratch/"
NORM = "1d7f160cd63b7810a638baa1e720c1ec7ff11eff5587278d17632dc875dd6448"
MEMBERS = {
    FT + "ufno-2d.pt": "e37995af3728e7e64c0bdba39dd7012098cfe305231e60518ca29dc11aaf0cdd",
    FT + "transolver.pt": "2aec2156d1352910703b7ea0ce29498f2f8c4be145db226b037d76520541d2dd",
    SCRATCH + "ufno-2d.pt": "9df3f3062c7d0a43148df7049262ca21267b49f4411010623ef29e326bccdcf3",
    SCRATCH + "transolver.pt": "847cd76e65c89ea37138913403ca86a1cb5d2565f64bae29e605a3e57871643e",
    SCRATCH
    + "transolver-xl.pt": "48034be6f535006f4330df69fc7f625f01137177969f62cb8d36fa548af0fad2",
    FT
    + "stability_classifier.pt": "1aa27d11aee91e5893333b3be589fef928ce21ecfc8557ec832928ac31a0281a",
    FT + "norm_stats.npz": NORM,
    SCRATCH + "norm_stats.npz": NORM,
}
COLUMNS = {
    "fund[:, 0]": "thrust",
    "fund[:, 1]": "current",
    "fund[:, 2]": "angle",
    "fund[:, 3]": "erosion",
    "gp[:, 0]": "voltage",
    "gp[:, 1]": "flow",
    "gp[:, 9]": "thickness",
}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_bundle(path: Path) -> dict[str, str]:
    if path.is_dir():
        hashes = {name: _sha(path / name) for name in MEMBERS}
    else:
        if _sha(path) != ARCHIVE_SHA:
            raise ValueError("Unexpected public archive digest")
        with zipfile.ZipFile(path) as archive:
            hashes = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in MEMBERS}
    for name, expected in MEMBERS.items():
        if hashes[name] != expected:
            raise ValueError(f"Public model file changed: {name}")
    return hashes


def _unique(nodes, name: str):
    matches = [node for node in nodes if getattr(node, "name", None) == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one definition of {name}")
    return matches[0]


def check_prediction(source: str, method: str) -> str:
    cls, name = method.split(".")
    fn = _unique(_unique(ast.parse(source).body, cls).body, name)
    digest = hashlib.sha256(ast.get_source_segment(source, fn).encode()).hexdigest()
    if digest != PREDICTION_SHA[method]:
        raise ValueError(f"Review aggregation/decoder changes in {method}: {digest}")
    return digest


def emit(source: str) -> str:
    """Translate one straight-line NumPy expression per binding, failing closed."""
    module = ast.parse(source)
    fn = _unique(module.body, "_derive_analytical")
    if ast.unparse(fn.args) != "fund: np.ndarray, gp: np.ndarray" or fn.decorator_list:
        raise ValueError("Unsupported derivation signature")
    lines = [
        START,
        "def derive (thrust current angle erosion voltage flow thickness : Rat) : Outputs :=",
    ]
    names = set()

    def expr(node: ast.expr) -> str:
        if isinstance(node, ast.Name) and node.id in names:
            return node.id
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            # The theorem interprets decimal source literals as rationals, not IEEE bits.
            number = Fraction(ast.get_source_segment(source, node))
            return (
                f"({number.numerator} / {number.denominator})"
                if number.denominator != 1
                else str(number)
            )
        if isinstance(node, ast.Subscript) and ast.unparse(node) in COLUMNS:
            return COLUMNS[ast.unparse(node)]
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "np.maximum"
            and len(node.args) == 2
            and not node.keywords
        ):
            return f"(max {expr(node.args[0])} {expr(node.args[1])})"
        if isinstance(node, ast.BinOp):
            left = expr(node.left)
            if isinstance(node.op, ast.Pow) and ast.unparse(node.right) == "2":
                return f"({left} * {left})"
            if isinstance(node.op, (ast.Mult, ast.Div)):
                op = "*" if isinstance(node.op, ast.Mult) else "/"
                return f"({left} {op} {expr(node.right)})"
        raise ValueError(f"Unsupported head expression: {ast.unparse(node)}")

    constants = {"XENON_MASS_KG", "SCCM_XE_TO_KG_S", "G0_M_S2"}
    inputs = [
        node
        for node in module.body
        if isinstance(node, ast.Assign) and any(ast.unparse(t) in constants for t in node.targets)
    ]
    # Reject alternate assignments or updates to imported constants instead
    # of silently choosing one value and proving the wrong formula.
    for node in ast.walk(module):
        if (
            isinstance(node, ast.Name)
            and node.id in constants
            and isinstance(node.ctx, ast.Store)
            and not any(node in step.targets for step in inputs)
        ):
            raise ValueError(f"Unsupported constant assignment: {node.id}")
    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    if not body:
        raise ValueError("Empty analytical head")
    for step in inputs + body[:-1]:
        if not (
            isinstance(step, ast.Assign)
            and len(step.targets) == 1
            and isinstance(step.targets[0], ast.Name)
        ):
            raise ValueError(f"Unsupported head statement: {ast.unparse(step)}")
        name = step.targets[0].id
        if name in names or name in COLUMNS.values() or name in {"np", "fund", "gp"}:
            raise ValueError(f"Unexpected rebinding of {name}")
        lines.append(f"  let {name} : Rat := {expr(step.value)}")
        names.add(name)
    result = body[-1]
    if not isinstance(result, ast.Return) or not isinstance(result.value, ast.Call):
        raise TypeError("Expected a return of np.stack")
    stack = result.value
    if (
        ast.unparse(stack.func) != "np.stack"
        or len(stack.args) != 1
        or not isinstance(stack.args[0], ast.List)
        or [ast.unparse(k) for k in stack.keywords] != ["axis=1"]
    ):
        raise ValueError("Unexpected output layout")
    lines.append("  ⟨" + ", ".join(expr(col) for col in stack.args[0].elts) + "⟩")
    return "\n".join(lines + [END])


def check_head(source: str, lean: str) -> None:
    if lean.count(START) != 1 or lean.count(END) != 1 or emit(source) not in lean:
        raise ValueError("TwinBounds.lean differs from the loader. Review --emit and recheck Lean.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="print the generated Lean definition")
    parser.add_argument(
        "--bundle", type=Path, help="verify graphic-ai-twin-v3.zip or installed directory"
    )
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    loader = LOADER.read_text(encoding="utf-8")
    if args.emit:
        print(emit(loader))
        return
    try:
        check_head(loader, LEAN.read_text(encoding="utf-8"))
        report = {
            "extracted_head_matches": True,
            "prediction_sha256": {
                name: check_prediction(
                    loader if name.startswith("Stage") else STUDIO.read_text(encoding="utf-8"), name
                )
                for name in PREDICTION_SHA
            },
            "verified_bundle_members": check_bundle(args.bundle) if args.bundle else None,
            "scope": "Source correspondence only. Run Lean separately. No IEEE, network or accuracy proof.",
        }
    except (ValueError, TypeError, OSError, SyntaxError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    text = json.dumps(report, indent=2) + "\n"
    if args.output_json:
        args.output_json.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
