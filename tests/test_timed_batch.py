"""Offline checks for the time-bounded batch."""

import json
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from decomp_judge import timed_batch
from decomp_judge.repair_coder import application_snapshot


def test_missing_usage_is_not_reported_as_zero() -> None:
    assert (
        timed_batch.reported_tokens({"requests": 1, "usage_events": 0, "total_tokens": 0}) is None
    )
    assert timed_batch.reported_tokens({"requests": 0, "usage_events": 0, "total_tokens": 0}) == 0
    assert timed_batch.reported_tokens({"requests": 1, "usage_events": 1, "total_tokens": 10}) == 10


def test_deadline_stops_before_starting_a_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arms = ["baseline", "generic", "guided-no-cards", "guided-cards"]
    tasks = tmp_path / "tasks.yaml"
    tasks.write_text(yaml.safe_dump({"dataset": "test", "task_ids": ["000002"], "arms": arms}))
    inputs = tmp_path / "prepared"
    specs = inputs / "specifications"
    specs.mkdir(parents=True)
    (specs / "000002.txt").write_text("Build an app\n")
    (inputs / "preparation.json").write_text(
        json.dumps({"task_ids": ["000002"], "arms": arms, "dataset_sha256": "dataset-hash"})
    )
    for arm in arms:
        app = inputs / "inputs" / arm / "task-000002" / "app"
        app.mkdir(parents=True)
        (app / "index.html").write_text("test")
    files = application_snapshot(inputs / "inputs" / arms[0] / "task-000002" / "app")
    hashes = tmp_path / "hashes.json"
    hashes.write_text(
        json.dumps({"dataset_sha256": "dataset-hash", "tasks": {"000002": {"files": files}}})
    )
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "000002",
                "instruction": "Build an app",
                "ui_instruct": [{"task": "open", "expected_result": "page"}],
            }
        )
        + "\n"
    )
    ui = tmp_path / "ui.yaml"
    ui.write_text(
        yaml.safe_dump(
            {
                "api_base": "http://unused",
                "model": "fake",
                "node_bin": "node",
                "app_python": "python",
                "dataset": "test",
                "pr": "none",
                "max_steps": 12,
                "parallel_apps": 1,
            }
        )
    )
    exe = tmp_path / "opencode.exe"
    exe.touch()
    monkeypatch.setenv("LITELLM_API_KEY", "test-key")
    monkeypatch.setattr(timed_batch, "committed_version", lambda **_: ("a" * 40, "test"))
    ticks = iter([0.0, 0.1])
    monkeypatch.setattr(timed_batch, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    output = tmp_path / "out"
    timed_batch.run_batch(
        tasks, inputs, dataset, ui, exe, hashes, output, soft_seconds=0.000000002, hard_seconds=1
    )
    state = json.loads((output / "progress.json").read_text(encoding="utf-8"))
    assert state["status"] == "time_limit"
    assert state["current"] == "ui/baseline/000002"
    assert state["records"] == []


def test_resume_preserves_completed_work_and_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reuse the minimal prepared inputs from the deadline test.
    test_deadline_stops_before_starting_a_stage(tmp_path, monkeypatch)
    out = tmp_path / "out"
    progress = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    log = out / "failed.log"
    log.write_text("failed")
    start = datetime.fromisoformat(progress["started_utc"]).timestamp()
    os.utime(log, (start + 1, start + 1))
    progress.update(
        status="stopped_on_error",
        current="pipeline/guided-no-cards/000002",
        soft_seconds=10,
        hard_seconds=12,
        records=[{"log": str(log), "status": "failed"}],
    )
    (out / "progress.json").write_text(json.dumps(progress), encoding="utf-8")
    repaired = out / "pipelines/guided-no-cards/task-000002/iteration-00/repair"
    (repaired / "app").mkdir(parents=True)
    (repaired / "app/index.html").write_text("repaired")
    (repaired / "manifest-after.json").write_text(
        json.dumps(application_snapshot(repaired / "app"))
    )
    ticks = iter([0.0, 10.0])
    monkeypatch.setattr(timed_batch, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    timed_batch.run_batch(
        tmp_path / "tasks.yaml",
        tmp_path / "prepared",
        tmp_path / "dataset.jsonl",
        tmp_path / "ui.yaml",
        tmp_path / "opencode.exe",
        tmp_path / "hashes.json",
        out,
        soft_seconds=10,
        hard_seconds=12,
        resume_000002=True,
    )
    resumed = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    assert resumed["status"] == "time_limit"
    assert resumed["current"] == "pipeline/guided-no-cards/000002-resume-01"
    assert resumed["previous_active_seconds"] == pytest.approx(1, abs=0.1)
    assert (out / "progress-before-resume.json").exists()
    assert len(resumed["records"]) == 1
