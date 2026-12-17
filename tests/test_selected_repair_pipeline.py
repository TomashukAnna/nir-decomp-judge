"""Offline test for connecting selection to the bounded repair loop."""

import json
from pathlib import Path
from typing import Any

from mlflow import MlflowClient

from decomp_judge import selected_repair_pipeline
from decomp_judge.devai_smoke import TrackingSettings
from decomp_judge.requirement_bank_selector import RequirementSelection, SelectedRequirement
from decomp_judge.selector_usage import SelectorUsage, TokenUsage


def test_selected_requirements_are_fixed_before_repair(tmp_path: Path, monkeypatch: Any) -> None:
    spec = tmp_path / "spec.txt"
    spec.write_text("Users submit surveys.", encoding="utf-8")
    app = tmp_path / "app"
    app.mkdir()
    (app / "main.txt").write_text("source", encoding="utf-8")
    selector_config = tmp_path / "selector.yaml"
    selector_config.write_text(
        "\n".join(
            [
                "bank: bank.json",
                "taxonomy: taxonomy.json",
                "api_base: https://example.invalid/v1",
                "embedding_model: e5",
                "qwen_model: qwen",
                "embedding_cache: cache-e5.json",
                "qwen_cache: cache-qwen.json",
                "min_similarity: 0.7",
                "top_k: 1",
                "facet_boost: 0.0",
            ]
        ),
        encoding="utf-8",
    )
    repair_config = tmp_path / "repair.yaml"
    repair_config.write_text("task: ignored\n", encoding="utf-8")
    config = tmp_path / "pipeline.yaml"
    config.write_text(
        "\n".join(
            [
                f"selector_config: {selector_config}",
                f"repair_config: {repair_config}",
                "dataset: test",
                "pr: not-opened",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        selected_repair_pipeline,
        "committed_version",
        lambda **_kwargs: ("a" * 40, "test/selected-pipeline"),
    )
    selection = RequirementSelection(
        specification_sha256="a" * 64,
        selected_facets=["forms"],
        requirements=[
            SelectedRequirement(
                requirement_id="form.submit",
                criteria="A user can submit a form.",
                rule="llm",
                checker_status="not_applicable",
                rule_matched=False,
                similarity=0.9,
            )
        ],
        usage=SelectorUsage(
            embedding=TokenUsage(requests=1, input_tokens=10, total_tokens=10, usage_events=1),
            router=TokenUsage(
                requests=1,
                input_tokens=5,
                output_tokens=2,
                total_tokens=7,
                usage_events=1,
            ),
        ),
    )
    monkeypatch.setattr(selected_repair_pipeline, "select_requirements", lambda *_args: selection)
    calls: list[dict[str, Any]] = []

    def fake_repair(*args: Any, **kwargs: Any) -> str:
        calls.append({"requirements": args[3], **kwargs})
        output = args[5]
        output.mkdir()
        judge = output / "iteration-00" / "judge"
        judge.mkdir(parents=True)
        (judge / "tokens.json").write_text(json.dumps({"totals": {"total": 13}}), encoding="utf-8")
        repair = output / "iteration-00" / "repair"
        repair.mkdir()
        (repair / "tokens.json").write_text(json.dumps({"totals": {"total": 17}}), encoding="utf-8")
        (output / "pipeline-summary.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "final_fail_count": 0,
                    "final_application": "fixed-app",
                }
            ),
            encoding="utf-8",
        )
        return "repair-run"

    monkeypatch.setattr(selected_repair_pipeline, "run_repair_pipeline", fake_repair)
    tracking = TrackingSettings(
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        mlflow_experiment_name="selected-pipeline-test",
    )
    output = tmp_path / "output"
    run_id = selected_repair_pipeline.run(
        tmp_path / "opencode.exe",
        config,
        spec,
        app,
        output,
        "webgen-000001",
        tracking,
    )
    selected = json.loads(
        (output / "selection" / "judge-requirements.json").read_text(encoding="utf-8")
    )
    assert selected == [{"requirement_id": "form.submit", "criteria": "A user can submit a form."}]
    assert calls[0]["nested"] is True
    assert calls[0]["task"] == "webgen-000001"
    tokens = json.loads((output / "selection" / "tokens.json").read_text(encoding="utf-8"))
    assert tokens["totals"]["total_tokens"] == 17
    record = MlflowClient(tracking_uri=tracking.mlflow_tracking_uri).get_run(run_id)
    assert record.info.status == "FINISHED"
    assert record.data.metrics["selected_requirement_count"] == 1
    assert record.data.metrics["selector_tokens"] == 17
    assert record.data.metrics["judge_tokens"] == 13
    assert record.data.metrics["selector_and_judge_tokens"] == 30
    assert record.data.metrics["repair_tokens"] == 17
