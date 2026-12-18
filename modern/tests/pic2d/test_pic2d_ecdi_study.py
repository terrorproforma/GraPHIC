"""Prospective split, cost accounting and fail-closed collection (CPU only)."""

import json
import shlex
from collections import defaultdict

import pytest

from modern.scripts import plan_ecdi_study as study


def test_plan_preflight_and_split():
    plan = study.plan()
    assert plan == study.plan()
    assert plan["total_jobs"] == 42
    assert plan["total_steps"] == 3_584_000
    assert plan["max_pairs"] == 524_288
    assert plan["particle_steps"] == 1_644_167_168_000
    groups = defaultdict(list)
    for i, job in enumerate(plan["jobs"]):
        assert job["index"] == i
        cfg = study.export.solver.ECDIConfig(**job["config"])
        assert job["case_id"] == study.export.case_id(cfg)
        assert study.export._parameters(cfg)["mach"] == pytest.approx(job["mach"])
        assert cfg.dt_s * cfg.steps == pytest.approx(320e-9)
        assert cfg.dt_s * cfg.diagnostic_interval == pytest.approx(125e-12, abs=1e-18)
        groups[job["case_id"]].append(job)
    assert len(groups) == 7
    for jobs in groups.values():
        assert len({job["split"] for job in jobs}) == 1
        assert len({job["config"]["seed"] for job in jobs}) == 2
        assert {job["variant"] for job in jobs} == {"base", "time", "mesh"}
    assert {j["mach"] for j in plan["jobs"] if j["split"] == "held_out"} == {180, 500}
    assert {100, 300, 900} <= {j["mach"] for j in plan["jobs"] if j["split"] == "train"}


def test_dry_run_and_explicit_launch(tmp_path, capsys, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected solver launch")

    monkeypatch.setattr(study.export.solver, "run_ecdi_2d_theta", unexpected)
    args = ["--root", str(tmp_path)]
    assert study.main(args) == 0
    assert json.loads(capsys.readouterr().out) == study.plan()
    assert not list(tmp_path.iterdir())
    for flags in (
        ["--run-index", "0"],
        ["--device", "cuda"],
        ["--device", "cuda", "--run-index", "-1"],
        ["--device", "cpu", "--run-index", "0"],
        ["--device", "cuda", "--run-index", "42"],
    ):
        with pytest.raises(SystemExit):
            study.main(args + flags)
    (tmp_path / study.plan()["jobs"][0]["name"]).mkdir()
    with pytest.raises(SystemExit):
        study.main(args + ["--device", "cuda", "--run-index", "0"])


def test_quick_excluded(tmp_path):
    assert study.main(["--quick", "--root", str(tmp_path)]) == 0
    assert (tmp_path / "smoke/evidence.json").exists()
    assert not (tmp_path / "smoke/rows.jsonl").exists()
    assert study.summarize(tmp_path, study.plan())["counts"] == {"missing": 42}


def test_audit_rejections_and_mismatched_settings(tmp_path):
    plan = study.plan()
    job = plan["jobs"][0]
    folder = tmp_path / job["name"]
    folder.mkdir()
    evidence = {
        "config": job["config"],
        "backend": "warp-cuda",
        "quick": False,
        "rejected": ["drift"],
    }
    (folder / "evidence.json").write_text(json.dumps(evidence))
    result = study.summarize(tmp_path, plan)
    assert result["counts"] == {"missing": 41, "rejected": 1}
    assert result["fit_command"] is None
    assert study.inspect_job(tmp_path, {**job, "config": {}})["status"] == "invalid"
    (folder / "rows.jsonl").write_text("{}")
    assert study.inspect_job(tmp_path, job)["status"] == "invalid"


def test_fit_invitation_only_for_complete_paired_study(tmp_path, monkeypatch):
    plan = study.plan()
    rates = {"base": 1, "mesh": 1.05, "time": 0.94}
    monkeypatch.setattr(
        study,
        "inspect_job",
        lambda root, j: {"status": "accepted", "nu_resolved_s": rates[j["variant"]]},
    )
    result = study.summarize(tmp_path / "with spaces", plan)
    assert len(result["relative_changes_from_base"]) == 14
    assert result["relative_changes_from_base"]["M80_seed100"] == pytest.approx(
        {"mesh": 0.05, "time": -0.06}
    )
    assert len(result["relative_seed_spread"]) == 7
    assert set(result["relative_seed_spread"].values()) == {0.0}
    command = shlex.split(result["fit_command"])
    rows = command[command.index("--rows") + 1 : command.index("--hold-out")]
    assert len(rows) == 14
    assert all("_base/rows.jsonl" in row for row in rows)
    holdout = command[command.index("--hold-out") + 1 : command.index("--out-dir")]
    assert len(holdout) == 2
    assert set(holdout) == {j["case_id"] for j in plan["jobs"] if j["split"] == "held_out"}
