"""Run a bounded repair loop driven by a critic without bank requirements."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Literal

import mlflow
import yaml
from pydantic import BaseModel, ConfigDict, Field

import decomp_judge.generic_critic as generic_critic
import decomp_judge.repair_coder as repair_coder
from decomp_judge.devai_smoke import TrackingSettings, committed_version
from decomp_judge.repair_coder import RepairRequest


class GenericRepairPipelineConfig(BaseModel):
    """Fixed limits for the no-bank comparison arm."""

    model_config = ConfigDict(extra="forbid")

    opencode_config: Path
    critic_instruction: Path
    repair_instruction: Path
    max_repair_iterations: int = Field(default=2, ge=0, le=3)
    critic_max_steps: int = Field(default=16, gt=0)
    repair_max_steps: int = Field(default=24, gt=0)
    critic_max_issues: int = Field(default=8, gt=0)
    dataset: str = Field(min_length=1)
    task: str = Field(min_length=1)
    pr: str = Field(min_length=1)


def load_config(path: Path) -> GenericRepairPipelineConfig:
    """Load a strict configuration for the no-bank repair loop."""
    return GenericRepairPipelineConfig.model_validate(
        yaml.safe_load(path.read_text(encoding="utf-8"))
    )


def run(
    executable: Path,
    config_path: Path,
    specification_path: Path,
    source_app: Path,
    output: Path,
    tracking: TrackingSettings,
    *,
    nested: bool = False,
) -> str:
    """Critique and repair one application without selector or bank input."""
    config = load_config(config_path)
    specification = specification_path.read_text(encoding="utf-8")
    if not specification.strip():
        raise ValueError("Specification must not be empty")
    source_app = source_app.resolve()
    output = output.resolve()
    if output.is_relative_to(source_app):
        raise ValueError("Output directory must be outside the source application")
    commit, branch = committed_version(allow_untracked_under=(Path("results"),))
    try:
        output.mkdir(parents=True)
    except FileExistsError as exc:
        raise FileExistsError(f"Refusing to overwrite: {output}") from exc
    config_text = config_path.read_text(encoding="utf-8")
    mlflow.set_tracking_uri(tracking.mlflow_tracking_uri)
    mlflow.set_experiment(tracking.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{branch}-generic-repair-pipeline", nested=nested) as active:
        run_id = str(active.info.run_id)
        mlflow.set_tags(
            {
                "stage": "ablation",
                "dataset": config.dataset,
                "model_family": "qwen-generic-critic,qwen-repair",
                "pr": config.pr,
                "commit": commit,
                "task": config.task,
                "mlflow.note.content": (
                    "No-bank comparison arm. The critic sees only the specification and "
                    "application, then gives evidence-backed issues to the same repair coder."
                ),
            }
        )
        mlflow.log_params(
            {
                "commit": commit,
                "seed": tracking.seed,
                "max_repair_iterations": config.max_repair_iterations,
                "critic_max_steps": config.critic_max_steps,
                "repair_max_steps": config.repair_max_steps,
                "critic_max_issues": config.critic_max_issues,
            }
        )
        mlflow.log_text(config_text, "inputs/config.yaml")
        mlflow.log_text(specification, "inputs/specification.txt")
        current_app = source_app
        iterations: list[dict[str, object]] = []
        started = perf_counter()
        status: Literal["completed", "repair_limit_reached"] = "repair_limit_reached"
        final_issue_count = 0
        for index in range(config.max_repair_iterations + 1):
            iteration = output / f"iteration-{index:02d}"
            iteration.mkdir()
            critic_output = iteration / "critic"
            critic_run_id = generic_critic.run(
                executable,
                config.opencode_config,
                config.critic_instruction,
                specification_path,
                current_app,
                critic_output,
                generic_critic.GenericCriticSettings(
                    max_steps=config.critic_max_steps,
                    max_issues=config.critic_max_issues,
                    dataset=config.dataset,
                    task=config.task,
                    pr=config.pr,
                ),
                tracking,
                nested=True,
            )
            critique = generic_critic.GenericCritique.model_validate_json(
                (critic_output / "critique.json").read_text(encoding="utf-8")
            )
            final_issue_count = len(critique.failed_requirements)
            record: dict[str, object] = {
                "iteration": index,
                "application": str(current_app),
                "critic_run_id": critic_run_id,
                "issue_count": final_issue_count,
            }
            if not critique.failed_requirements:
                iterations.append(record)
                status = "completed"
                break
            if index == config.max_repair_iterations:
                iterations.append(record)
                break
            request = RepairRequest(failed_requirements=critique.failed_requirements)
            request_path = iteration / "repair-request.json"
            request_path.write_text(request.model_dump_json(indent=2) + "\n", encoding="utf-8")
            repair_output = iteration / "repair"
            repair_run_id = repair_coder.run(
                executable,
                config.opencode_config,
                config.repair_instruction,
                specification_path,
                request_path,
                current_app,
                repair_output,
                repair_coder.RepairSettings(
                    max_steps=config.repair_max_steps,
                    dataset=config.dataset,
                    task=config.task,
                    pr=config.pr,
                ),
                tracking,
                nested=True,
            )
            record["repair_run_id"] = repair_run_id
            record["repair_request"] = str(request_path)
            record["repaired_application"] = str(repair_output / "app")
            iterations.append(record)
            current_app = repair_output / "app"
        summary = {
            "run_id": run_id,
            "commit": commit,
            "config_path": str(config_path),
            "seed": tracking.seed,
            "status": status,
            "max_repair_iterations": config.max_repair_iterations,
            "iterations": iterations,
            "final_application": str(current_app),
            "final_issue_count": final_issue_count,
        }
        (output / "pipeline-summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        mlflow.log_dict(summary, "outputs/pipeline-summary.json")
        mlflow.log_metrics(
            {
                "repair_iterations": sum("repair_run_id" in item for item in iterations),
                "critic_iterations": len(iterations),
                "final_issue_count": final_issue_count,
                "completed": int(status == "completed"),
                "pipeline_seconds": perf_counter() - started,
            }
        )
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/generic-repair-pipeline.yaml"))
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if not args.spec.read_text(encoding="utf-8").strip():
        parser.error("Specification is empty")
    if not args.app.is_dir():
        parser.error("Application directory does not exist")
    if not args.execute:
        print(
            f"DRY RUN: generic critic; maximum repairs: {config.max_repair_iterations}; "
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
        TrackingSettings(),
    )
    print(f"Generic repair pipeline completed. MLflow run: {run_id}; output: {args.output}")


if __name__ == "__main__":
    main()
