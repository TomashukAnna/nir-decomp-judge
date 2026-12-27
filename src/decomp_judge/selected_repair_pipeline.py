"""Select bank requirements, then run the bounded judge-repair loop."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mlflow
import yaml
from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.devai_smoke import TrackingSettings, committed_version
from decomp_judge.llm_requirement_selector import (
    AdaptedSelection,
    LlmRequirementSelectionConfig,
    select_and_adapt,
)
from decomp_judge.repair_pipeline import run as run_repair_pipeline
from decomp_judge.requirement_bank_selector import (
    RequirementSelection,
    RequirementSelectionConfig,
    select_requirements,
)

SelectorConfig = RequirementSelectionConfig | LlmRequirementSelectionConfig


def load_selector_config(path: Path) -> SelectorConfig:
    """Choose the selector variant by the optional `method` key; E5 stays the default."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and raw.get("method") == "llm_adapt":
        return LlmRequirementSelectionConfig.model_validate(raw)
    return RequirementSelectionConfig.model_validate(raw)


def run_selector(
    specification: str, config: SelectorConfig
) -> RequirementSelection | AdaptedSelection:
    """Run the configured selector variant."""
    if isinstance(config, LlmRequirementSelectionConfig):
        return select_and_adapt(specification, config)
    return select_requirements(specification, config)


class SelectedRepairPipelineConfig(BaseModel):
    """Paths and experiment metadata for one selected-requirements run."""

    model_config = ConfigDict(extra="forbid")

    selector_config: Path
    repair_config: Path
    dataset: str = Field(min_length=1)
    pr: str = Field(min_length=1)


def load_config(path: Path) -> SelectedRepairPipelineConfig:
    """Load the strict top-level configuration without any credentials."""
    return SelectedRepairPipelineConfig.model_validate(
        yaml.safe_load(path.read_text(encoding="utf-8"))
    )


def _reported_role_tokens(output: Path, role: str) -> int:
    """Sum reported OpenCode tokens for one role across bounded iterations."""
    total = 0
    for path in output.glob(f"iteration-*/{role}/tokens.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        value = payload.get("totals", {}).get("total")
        if type(value) is int and value >= 0:
            total += value
    return total


def run(
    executable: Path,
    config_path: Path,
    specification_path: Path,
    source_app: Path,
    output: Path,
    task: str,
    tracking: TrackingSettings,
    *,
    nested: bool = False,
) -> str:
    """Fix one application against the checklist selected before its first judgment."""
    config = load_config(config_path)
    specification = specification_path.read_text(encoding="utf-8")
    if not specification.strip():
        raise ValueError("Specification must not be empty")
    output = output.resolve()
    source_app = source_app.resolve()
    if not source_app.is_dir():
        raise ValueError(f"Application directory does not exist: {source_app}")
    if output.is_relative_to(source_app):
        raise ValueError("Output directory must be outside the source application")
    commit, branch = committed_version(allow_untracked_under=(Path("results"),))
    try:
        output.mkdir(parents=True)
    except FileExistsError as exc:
        raise FileExistsError(f"Refusing to overwrite: {output}") from exc
    selector_config = load_selector_config(config.selector_config)
    config_text = config_path.read_text(encoding="utf-8")
    mlflow.set_tracking_uri(tracking.mlflow_tracking_uri)
    mlflow.set_experiment(tracking.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{branch}-selected-repair-pipeline", nested=nested) as active:
        run_id = str(active.info.run_id)
        mlflow.set_tags(
            {
                "stage": "ablation",
                "dataset": config.dataset,
                "model_family": "qwen-selector,qwen-judge,qwen-repair",
                "pr": config.pr,
                "commit": commit,
                "task": task,
                "mlflow.note.content": (
                    "Select a fixed train-derived requirement checklist before judging, then "
                    "repair only FAIL verdicts in bounded isolated iterations."
                ),
            }
        )
        mlflow.log_params(
            {
                "commit": commit,
                "seed": tracking.seed,
                "task": task,
                "selector_config": str(config.selector_config),
                "repair_config": str(config.repair_config),
                "source_application": str(source_app),
            }
        )
        mlflow.log_text(config_text, "inputs/config.yaml")
        mlflow.log_text(
            config.selector_config.read_text(encoding="utf-8"), "inputs/selector-config.yaml"
        )
        mlflow.log_text(
            config.repair_config.read_text(encoding="utf-8"), "inputs/repair-config.yaml"
        )
        mlflow.log_text(specification, "inputs/specification.txt")
        started = perf_counter()
        selection_started = perf_counter()
        selection = run_selector(specification, selector_config)
        selection_seconds = perf_counter() - selection_started
        if isinstance(selection, AdaptedSelection):
            selection_method, implicit_count = "llm_adapt", selection.implicit_count()
        else:
            selection_method, implicit_count = "qwen_facet_e5", 0
        mlflow.log_param("selector_method", selection_method)
        selection_dir = output / "selection"
        selection_dir.mkdir()
        selection_path = selection_dir / "selected-requirements.json"
        selection_path.write_text(selection.model_dump_json(indent=2) + "\n", encoding="utf-8")
        judge_requirements_path = selection_dir / "judge-requirements.json"
        judge_requirements_path.write_text(
            json.dumps(selection.judge_requirements(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        hints = selection.hints if isinstance(selection, AdaptedSelection) else []
        hints_path = selection_dir / "judge-hints.json"
        hints_path.write_text(
            json.dumps([row.model_dump() for row in hints], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        selector_tokens = selection.usage.as_artifact()
        (selection_dir / "tokens.json").write_text(
            json.dumps(selector_tokens, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        mlflow.log_dict(selection.model_dump(mode="json"), "outputs/selected-requirements.json")
        mlflow.log_dict(selector_tokens, "outputs/selection-tokens.json")
        repair_run_id = run_repair_pipeline(
            executable,
            config.repair_config,
            specification_path,
            judge_requirements_path,
            source_app,
            output / "repair",
            tracking,
            nested=True,
            task=task,
            hints_path=hints_path,
        )
        repair_summary = json.loads(
            (output / "repair" / "pipeline-summary.json").read_text(encoding="utf-8")
        )
        judge_tokens = _reported_role_tokens(output / "repair", "judge")
        repair_tokens = _reported_role_tokens(output / "repair", "repair")
        selector_total = selection.usage.totals().total_tokens
        summary = {
            "run_id": run_id,
            "commit": commit,
            "config_path": str(config_path),
            "seed": tracking.seed,
            "task": task,
            "selected_requirement_count": len(selection.requirements),
            "selected_facets": selection.selected_facets,
            "repair_pipeline_run_id": repair_run_id,
            "repair_status": repair_summary["status"],
            "final_fail_count": repair_summary["final_fail_count"],
            "final_application": repair_summary["final_application"],
            "selector_method": selection_method,
            "implicit_requirement_count": implicit_count,
            "selector_seconds": selection_seconds,
            "selector_tokens": selector_total,
            "judge_tokens": judge_tokens,
            "selector_and_judge_tokens": selector_total + judge_tokens,
            "repair_tokens": repair_tokens,
        }
        (output / "pipeline-summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        mlflow.log_dict(summary, "outputs/pipeline-summary.json")
        mlflow.log_metrics(
            {
                "selected_requirement_count": len(selection.requirements),
                "selected_facet_count": len(selection.selected_facets),
                "implicit_requirement_count": implicit_count,
                "selector_seconds": selection_seconds,
                "final_fail_count": float(repair_summary["final_fail_count"]),
                "completed": float(repair_summary["status"] == "completed"),
                "selector_tokens": selector_total,
                "judge_tokens": judge_tokens,
                "selector_and_judge_tokens": selector_total + judge_tokens,
                "repair_tokens": repair_tokens,
                "pipeline_seconds": perf_counter() - started,
            }
        )
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/selected-repair-pipeline.yaml")
    )
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    load_config(args.config)
    if not args.spec.read_text(encoding="utf-8").strip():
        parser.error("Specification is empty")
    if not args.app.is_dir():
        parser.error("Application directory does not exist")
    if not args.execute:
        print(
            "DRY RUN: selector will use the requirement bank, then the repair loop will run; "
            "no key or model call."
        )
        return
    if args.executable is None or args.output is None:
        parser.error("--executable and --output are required with --execute")
    run_id = run(
        args.executable,
        args.config,
        args.spec,
        args.app,
        args.output,
        args.task,
        TrackingSettings(),
    )
    print(f"Selected repair pipeline completed. MLflow run: {run_id}; output: {args.output}")


if __name__ == "__main__":
    main()
