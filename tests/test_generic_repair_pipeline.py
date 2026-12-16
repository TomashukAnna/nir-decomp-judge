"""Offline orchestration test for the no-bank comparison arm."""

import json
import shutil
from pathlib import Path
from typing import Any

import decomp_judge.generic_critic as generic_critic
import decomp_judge.repair_coder as repair_coder
from decomp_judge import generic_repair_pipeline
from decomp_judge.devai_smoke import TrackingSettings


def test_generic_issues_are_repaired_then_rechecked(tmp_path: Path, monkeypatch: Any) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "main.txt").write_text("before\n", encoding="utf-8")
    specification = tmp_path / "spec.txt"
    specification.write_text("Specification", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(
        "\n".join(
            [
                "opencode_config: opencode.json",
                "critic_instruction: configs/generic-critic.md",
                "repair_instruction: configs/repair-coder.md",
                "max_repair_iterations: 1",
                "critic_max_steps: 2",
                "repair_max_steps: 2",
                "critic_max_issues: 2",
                "dataset: test",
                "task: generic-loop",
                "pr: not-opened",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        generic_repair_pipeline,
        "committed_version",
        lambda **_kwargs: ("a" * 40, "test/generic-pipeline"),
    )
    critic_calls: list[Path] = []

    def fake_critic(*args: Any, **kwargs: Any) -> str:
        application, output = args[4], args[5]
        critic_calls.append(application)
        output.mkdir(parents=True)
        issues = []
        if application == app:
            issues = [
                {
                    "requirement_id": "G1",
                    "criteria": "Feature is present.",
                    "reason": "Feature is absent.",
                    "evidence": [],
                }
            ]
        (output / "critique.json").write_text(
            json.dumps({"failed_requirements": issues}), encoding="utf-8"
        )
        assert kwargs["nested"] is True
        return f"critic-{len(critic_calls)}"

    def fake_repair(*args: Any, **kwargs: Any) -> str:
        source, output = args[5], args[6]
        shutil.copytree(source, output / "app")
        (output / "app/main.txt").write_text("after\n", encoding="utf-8")
        assert kwargs["nested"] is True
        return "repair-1"

    monkeypatch.setattr(generic_critic, "run", fake_critic)
    monkeypatch.setattr(repair_coder, "run", fake_repair)
    output = tmp_path / "output"
    generic_repair_pipeline.run(
        tmp_path / "opencode.exe",
        config,
        specification,
        app,
        output,
        TrackingSettings(
            mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            mlflow_experiment_name="generic-pipeline-test",
        ),
    )
    summary = json.loads((output / "pipeline-summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["final_issue_count"] == 0
    assert len(summary["iterations"]) == 2
    assert critic_calls == [app, output / "iteration-00/repair/app"]
