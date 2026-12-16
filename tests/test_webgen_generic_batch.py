"""Offline test for the WebGen batch of the no-bank comparison arm."""

import json
from pathlib import Path
from typing import Any

from mlflow import MlflowClient

from decomp_judge import webgen_generic_batch
from decomp_judge.devai_smoke import TrackingSettings


def test_batch_extracts_specs_and_runs_generic_arm(tmp_path: Path, monkeypatch: Any) -> None:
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
    pipeline_config = tmp_path / "generic.yaml"
    pipeline_config.write_text("placeholder: true\n", encoding="utf-8")
    config = tmp_path / "batch.yaml"
    config.write_text(
        "\n".join(
            [
                f"generic_pipeline_config: {pipeline_config}",
                "dataset: test",
                "pr: not-opened",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        webgen_generic_batch,
        "committed_version",
        lambda **_kwargs: ("a" * 40, "test/generic-batch"),
    )
    calls: list[dict[str, Any]] = []

    def fake_pipeline(*args: Any, **kwargs: Any) -> str:
        specification, app, output = args[2], args[3], args[4]
        calls.append({"specification": specification, "application": app, **kwargs})
        output.mkdir(parents=True)
        (output / "pipeline-summary.json").write_text(
            json.dumps({"final_issue_count": 0, "status": "completed"}), encoding="utf-8"
        )
        return f"run-{app.parent.name}"

    monkeypatch.setattr(webgen_generic_batch, "run_generic_pipeline", fake_pipeline)
    tracking = TrackingSettings(
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        mlflow_experiment_name="generic-batch-test",
    )
    output = tmp_path / "output"
    run_id = webgen_generic_batch.run(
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
    assert all(call["nested"] is True for call in calls)
    assert (output / "specifications" / "000002.txt").read_text(encoding="utf-8") == (
        "Second specification\n"
    )
    record = MlflowClient(tracking_uri=tracking.mlflow_tracking_uri).get_run(run_id)
    assert record.info.status == "FINISHED"
    assert record.data.metrics["completed_tasks"] == 2
