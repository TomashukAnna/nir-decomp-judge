"""Offline tests for the sequential WebGen selected-repair batch."""

import json
from pathlib import Path
from typing import Any

from mlflow import MlflowClient

from decomp_judge import webgen_batch
from decomp_judge.devai_smoke import TrackingSettings


def test_batch_extracts_specs_and_records_each_task(tmp_path: Path, monkeypatch: Any) -> None:
    source = tmp_path / "test.jsonl"
    source.write_text(
        "\n".join(
            [
                json.dumps({"id": "000001", "instruction": "First specification"}),
                json.dumps({"id": "000002", "instruction": "Second specification"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    apps = tmp_path / "apps"
    for identifier in ("000001", "000002"):
        (apps / f"task-{identifier}" / "app").mkdir(parents=True)
    selected_config = tmp_path / "selected.yaml"
    selected_config.write_text("placeholder: true\n", encoding="utf-8")
    config = tmp_path / "batch.yaml"
    config.write_text(
        "\n".join(
            [
                f"selected_pipeline_config: {selected_config}",
                "dataset: test",
                "pr: not-opened",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        webgen_batch, "committed_version", lambda **_kwargs: ("a" * 40, "test/webgen-batch")
    )
    calls: list[dict[str, Any]] = []

    def fake_selected(*args: Any, **kwargs: Any) -> str:
        specification, app, output, task = args[2], args[3], args[4], args[5]
        calls.append(
            {
                "specification": specification,
                "application": app,
                "task": task,
                **kwargs,
            }
        )
        output.mkdir(parents=True)
        (output / "pipeline-summary.json").write_text(
            json.dumps(
                {
                    "selected_requirement_count": 2,
                    "final_fail_count": 0,
                    "repair_status": "completed",
                }
            ),
            encoding="utf-8",
        )
        return f"run-{task}"

    monkeypatch.setattr(webgen_batch, "run_selected_pipeline", fake_selected)
    tracking = TrackingSettings(
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        mlflow_experiment_name="webgen-batch-test",
    )
    output = tmp_path / "output"
    run_id = webgen_batch.run(
        tmp_path / "opencode.exe",
        config,
        source,
        apps,
        ["000002", "000001"],
        output,
        tracking,
    )
    summary = json.loads((output / "batch-summary.json").read_text(encoding="utf-8"))
    assert [record["webgen_id"] for record in summary["records"]] == ["000002", "000001"]
    assert [call["task"] for call in calls] == ["webgen-000002", "webgen-000001"]
    assert all(call["nested"] is True for call in calls)
    assert (output / "specifications" / "000002.txt").read_text(encoding="utf-8") == (
        "Second specification\n"
    )
    record = MlflowClient(tracking_uri=tracking.mlflow_tracking_uri).get_run(run_id)
    assert record.info.status == "FINISHED"
    assert record.data.metrics["completed_tasks"] == 2


def test_unknown_task_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "test.jsonl"
    source.write_text('{"id":"000001","instruction":"Only task"}\n', encoding="utf-8")
    try:
        webgen_batch.load_tasks(source, ["000002"])
    except ValueError as exc:
        assert "not found" in str(exc)
    else:
        raise AssertionError("Unknown WebGen IDs must be rejected")


def test_batch_continues_after_one_task_failure(tmp_path: Path, monkeypatch: Any) -> None:
    source = tmp_path / "test.jsonl"
    source.write_text(
        "\n".join(
            [
                json.dumps({"id": "000001", "instruction": "First specification"}),
                json.dumps({"id": "000002", "instruction": "Second specification"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    apps = tmp_path / "apps"
    for identifier in ("000001", "000002"):
        (apps / f"task-{identifier}" / "app").mkdir(parents=True)
    selected_config = tmp_path / "selected.yaml"
    selected_config.write_text("placeholder: true\n", encoding="utf-8")
    config = tmp_path / "batch.yaml"
    config.write_text(
        "\n".join(
            [
                f"selected_pipeline_config: {selected_config}",
                "dataset: test",
                "pr: not-opened",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        webgen_batch, "committed_version", lambda **_kwargs: ("a" * 40, "test/webgen-batch")
    )

    def fake_selected(*args: Any, **_kwargs: Any) -> str:
        output, task = args[4], args[5]
        if task == "webgen-000001":
            raise RuntimeError("provider unavailable")
        output.mkdir(parents=True)
        (output / "pipeline-summary.json").write_text(
            json.dumps(
                {
                    "selected_requirement_count": 1,
                    "final_fail_count": 0,
                    "repair_status": "completed",
                }
            ),
            encoding="utf-8",
        )
        return "run-000002"

    monkeypatch.setattr(webgen_batch, "run_selected_pipeline", fake_selected)
    output = tmp_path / "output"
    webgen_batch.run(
        tmp_path / "opencode.exe",
        config,
        source,
        apps,
        ["000001", "000002"],
        output,
        TrackingSettings(
            mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            mlflow_experiment_name="webgen-batch-test",
        ),
    )
    records = json.loads((output / "batch-summary.json").read_text(encoding="utf-8"))["records"]
    assert [record["status"] for record in records] == ["failed", "completed"]
    assert records[0]["error_type"] == "RuntimeError"
