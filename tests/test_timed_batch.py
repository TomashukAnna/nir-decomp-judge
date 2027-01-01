"""Offline checks for the time-bounded batch."""

import json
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
    tasks.write_text(yaml.safe_dump({"dataset": "test", "task_ids": ["000001"], "arms": arms}))
    inputs = tmp_path / "prepared"
    specs = inputs / "specifications"
    specs.mkdir(parents=True)
    (specs / "000001.txt").write_text("Build an app\n")
    (inputs / "preparation.json").write_text(
        json.dumps({"task_ids": ["000001"], "arms": arms, "dataset_sha256": "dataset-hash"})
    )
    for arm in arms:
        app = inputs / "inputs" / arm / "task-000001" / "app"
        app.mkdir(parents=True)
        (app / "index.html").write_text("test")
    files = application_snapshot(inputs / "inputs" / arms[0] / "task-000001" / "app")
    hashes = tmp_path / "hashes.json"
    hashes.write_text(
        json.dumps({"dataset_sha256": "dataset-hash", "tasks": {"000001": {"files": files}}})
    )
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "000001",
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
        tasks, inputs, dataset, ui, exe, hashes, output, soft_seconds=0.000000001, hard_seconds=1
    )
    state = json.loads((output / "progress.json").read_text(encoding="utf-8"))
    assert state["status"] == "time_limit"
    assert state["current"] == "ui/baseline/000001"
    assert state["records"] == []
