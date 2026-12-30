"""Offline orchestration tests for the bounded judge-repair loop."""

import json
import shutil
from pathlib import Path
from typing import Any

from mlflow import MlflowClient

import decomp_judge.judge_agent as judge_agent
import decomp_judge.repair_coder as repair_coder
from decomp_judge import repair_pipeline
from decomp_judge.devai_smoke import TrackingSettings


def write_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    app = tmp_path / "app"
    app.mkdir()
    (app / "main.txt").write_text("before\n", encoding="utf-8")
    specification = tmp_path / "spec.txt"
    specification.write_text("Specification", encoding="utf-8")
    requirements = tmp_path / "requirements.json"
    requirements.write_text(
        json.dumps([{"requirement_id": "R1", "criteria": "Provide a repaired feature"}]),
        encoding="utf-8",
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        "\n".join(
            [
                "opencode_config: opencode.json",
                "judge_instruction: configs/judge-agent.md",
                "repair_instruction: configs/repair-coder.md",
                "max_repair_iterations: 1",
                "judge_max_steps: 2",
                "repair_max_steps: 2",
                "dataset: test",
                "task: repair-loop",
                "pr: not-opened",
            ]
        ),
        encoding="utf-8",
    )
    return app, specification, requirements, config


def test_pipeline_repairs_then_rechecks(tmp_path: Path, monkeypatch: Any) -> None:
    app, specification, requirements, config = write_inputs(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        repair_pipeline, "committed_version", lambda **_kwargs: ("a" * 40, "test/pipeline")
    )
    judge_calls: list[Path] = []

    def fake_judge(*args: Any, **kwargs: Any) -> str:
        application, output = args[5], args[6]
        judge_calls.append(application)
        output.mkdir(parents=True)
        verdict = "PASS" if application != app else "FAIL"
        output.joinpath("verdicts.json").write_text(
            json.dumps(
                {
                    "verdicts": [
                        {
                            "requirement_id": "R1",
                            "verdict": verdict,
                            "reason": "Fixed" if verdict == "PASS" else "Missing feature",
                            "evidence": [],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        assert kwargs["nested"] is True
        return f"judge-{len(judge_calls)}"

    def fake_repair(*args: Any, **kwargs: Any) -> str:
        source, output = args[5], args[6]
        shutil.copytree(source, output / "app")
        (output / "app/main.txt").write_text("after\n", encoding="utf-8")
        assert kwargs["nested"] is True
        return "repair-1"

    monkeypatch.setattr(judge_agent, "run", fake_judge)
    monkeypatch.setattr(repair_coder, "run", fake_repair)
    tracking = TrackingSettings(
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        mlflow_experiment_name="repair-pipeline-test",
    )
    output = tmp_path / "output"
    run_id = repair_pipeline.run(
        tmp_path / "opencode.exe", config, specification, requirements, app, output, tracking
    )
    summary = json.loads((output / "pipeline-summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["final_fail_count"] == 0
    assert len(summary["iterations"]) == 2
    assert judge_calls == [app, output / "iteration-00/repair/app"]
    record = MlflowClient(tracking_uri=tracking.mlflow_tracking_uri).get_run(run_id)
    assert record.info.status == "FINISHED"
    assert record.data.metrics["repair_iterations"] == 1


def test_pipeline_stops_at_repair_limit(tmp_path: Path, monkeypatch: Any) -> None:
    app, specification, requirements, config = write_inputs(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        repair_pipeline, "committed_version", lambda **_kwargs: ("a" * 40, "test/pipeline")
    )

    def fake_judge(*args: Any, **kwargs: Any) -> str:
        output = args[6]
        output.mkdir(parents=True)
        output.joinpath("verdicts.json").write_text(
            json.dumps(
                {
                    "verdicts": [
                        {
                            "requirement_id": "R1",
                            "verdict": "FAIL",
                            "reason": "Still missing",
                            "evidence": [],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return "judge"

    def fake_repair(*args: Any, **kwargs: Any) -> str:
        shutil.copytree(args[5], args[6] / "app")
        return "repair"

    monkeypatch.setattr(judge_agent, "run", fake_judge)
    monkeypatch.setattr(repair_coder, "run", fake_repair)
    output = tmp_path / "output"
    repair_pipeline.run(
        tmp_path / "opencode.exe",
        config,
        specification,
        requirements,
        app,
        output,
        TrackingSettings(
            mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            mlflow_experiment_name="repair-pipeline-test",
        ),
    )
    summary = json.loads((output / "pipeline-summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "repair_limit_reached"
    assert summary["final_fail_count"] == 1
    assert len(summary["iterations"]) == 2


def test_guided_without_cards_accepts_empty_requirements_and_repairs(
    tmp_path: Path, monkeypatch: Any
) -> None:
    app, specification, requirements, config = write_inputs(tmp_path)
    requirements.write_text("[]", encoding="utf-8")
    with config.open("a", encoding="utf-8") as file:
        file.write("\njudge_mode: recommend\nuse_cards: false\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(repair_pipeline, "committed_version", lambda **_: ("a" * 40, "test"))
    calls: list[Path] = []

    def fake_judge(*args: Any, **kwargs: Any) -> str:
        application, output = args[5], args[6]
        calls.append(application)
        assert json.loads(args[4].read_text(encoding="utf-8")) == []
        assert kwargs["guidance"].use_cards is False
        findings = (
            []
            if len(calls) > 1
            else [
                {
                    "requirement_id": "X1",
                    "criteria": "Feature",
                    "reason": "Missing",
                    "evidence": [{"file": "main.txt", "line_start": 1, "line_end": 1}],
                }
            ]
        )
        output.mkdir(parents=True)
        (output / "verdicts.json").write_text(json.dumps({"verdicts": [], "findings": findings}))
        return "judge"

    def fake_repair(*args: Any, **kwargs: Any) -> str:
        request = json.loads(args[4].read_text(encoding="utf-8"))
        assert request["failed_requirements"][0]["requirement_id"] == "X1"
        shutil.copytree(args[5], args[6] / "app")
        return "repair"

    monkeypatch.setattr(judge_agent, "run", fake_judge)
    monkeypatch.setattr(repair_coder, "run", fake_repair)
    output = tmp_path / "output"
    repair_pipeline.run(
        tmp_path / "opencode.exe",
        config,
        specification,
        requirements,
        app,
        output,
        TrackingSettings(
            mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            mlflow_experiment_name="no-cards-test",
        ),
    )
    assert len(calls) == 2
    assert json.loads((output / "pipeline-summary.json").read_text())["final_fail_count"] == 0
