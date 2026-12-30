"""Orchestrate static judging and Qwen repair attempts for one application."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Literal

import mlflow
import yaml
from pydantic import BaseModel, ConfigDict, Field

import decomp_judge.judge_agent as judge_agent
import decomp_judge.repair_coder as repair_coder
from decomp_judge.devai_smoke import TrackingSettings, committed_version
from decomp_judge.guided_judge import Guidance, JudgeMode, load_guided, load_hints
from decomp_judge.judge_validator import Requirement, load_requirements
from decomp_judge.repair_coder import RepairIssue, RepairRequest
from decomp_judge.repair_request import build_request, load_report


class RepairPipelineConfig(BaseModel):
    """Fixed settings for a bounded judge-repair loop."""

    model_config = ConfigDict(extra="forbid")
    opencode_config: Path
    judge_instruction: Path
    repair_instruction: Path
    max_repair_iterations: int = Field(default=2, ge=0, le=3)
    judge_max_steps: int = Field(default=16, gt=0)
    repair_max_steps: int = Field(default=24, gt=0)
    judge_mode: JudgeMode = "strict"
    max_findings: int = Field(default=8, ge=1)
    use_cards: bool = True
    dataset: str = Field(min_length=1)
    task: str = Field(min_length=1)
    pr: str = Field(min_length=1)


def load_config(path: Path) -> RepairPipelineConfig:
    """Load a strict YAML configuration for the repair loop."""
    return RepairPipelineConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def guided_issues(requirements: list[Requirement], path: Path) -> list[RepairIssue]:
    """Join failed checklist cards and free findings into one repair hand-off."""
    judgment = load_guided(path)
    issues: list[RepairIssue] = []
    if any(row.verdict == "FAIL" for row in judgment.verdicts):
        issues.extend(build_request(requirements, load_report(path)).failed_requirements)
    issues.extend(RepairIssue.model_validate(row.model_dump()) for row in judgment.findings)
    return issues


def run(
    executable: Path,
    config_path: Path,
    specification_path: Path,
    requirements_path: Path,
    source_app: Path,
    output: Path,
    tracking: TrackingSettings,
    *,
    nested: bool = False,
    task: str | None = None,
    hints_path: Path | None = None,
) -> str:
    """Run judge → repair request → repair coder until success or a fixed limit."""
    config = load_config(config_path)
    if task is not None:
        config = config.model_copy(update={"task": task})
    specification = specification_path.read_text(encoding="utf-8")
    if not specification.strip():
        raise ValueError("Specification must not be empty")
    requirements = (
        load_hints(requirements_path)
        if config.judge_mode == "recommend" and not config.use_cards
        else load_requirements(requirements_path)
    )
    source_app = source_app.resolve()
    output = output.resolve()
    if output.is_relative_to(source_app):
        raise ValueError("Output directory must be outside the source application")
    guidance = (
        None
        if config.judge_mode == "strict"
        else Guidance(
            mode=config.judge_mode,
            hints=load_hints(hints_path) if hints_path is not None else [],
            max_findings=config.max_findings,
            use_cards=config.use_cards,
        )
    )
    commit, branch = committed_version(allow_untracked_under=(Path("results"),))
    try:
        output.mkdir(parents=True)
    except FileExistsError as exc:
        raise FileExistsError(f"Refusing to overwrite: {output}") from exc
    config_text = config_path.read_text(encoding="utf-8")
    mlflow.set_tracking_uri(tracking.mlflow_tracking_uri)
    mlflow.set_experiment(tracking.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{branch}-repair-pipeline", nested=nested) as active:
        run_id = str(active.info.run_id)
        mlflow.set_tags(
            {
                "stage": "repair",
                "dataset": config.dataset,
                "model_family": "qwen-judge-repair-loop",
                "pr": config.pr,
                "commit": commit,
                "task": config.task,
                "mlflow.note.content": (
                    "Bounded static judge-repair loop. Each repair runs in an isolated copy; "
                    "child MLflow runs contain judge and repair traces."
                ),
            }
        )
        mlflow.log_params(
            {
                "commit": commit,
                "seed": tracking.seed,
                "max_repair_iterations": config.max_repair_iterations,
                "judge_max_steps": config.judge_max_steps,
                "repair_max_steps": config.repair_max_steps,
                "judge_mode": config.judge_mode,
                "use_cards": config.use_cards,
                "opencode_config": str(config.opencode_config),
            }
        )
        mlflow.log_text(config_text, "inputs/config.yaml")
        mlflow.log_text(specification, "inputs/specification.txt")
        mlflow.log_text(requirements_path.read_text(encoding="utf-8"), "inputs/requirements.json")
        current_app = source_app
        iterations: list[dict[str, object]] = []
        started = perf_counter()
        status: Literal["completed", "repair_limit_reached"] = "repair_limit_reached"
        final_fail_count = 0
        for index in range(config.max_repair_iterations + 1):
            iteration = output / f"iteration-{index:02d}"
            iteration.mkdir()
            judge_output = iteration / "judge"
            judge_run_id = judge_agent.run(
                executable,
                config.opencode_config,
                config.judge_instruction,
                specification_path,
                requirements_path,
                current_app,
                judge_output,
                judge_agent.AgentSettings(
                    max_steps=config.judge_max_steps,
                    dataset=config.dataset,
                    task=config.task,
                    pr=config.pr,
                ),
                tracking,
                nested=True,
                guidance=guidance,
            )
            verdicts_path = judge_output / "verdicts.json"
            failures: list[RepairIssue] = []
            if guidance is not None:
                failures = guided_issues(requirements, verdicts_path)
            else:
                report = load_report(verdicts_path)
                if any(row.verdict == "FAIL" for row in report.verdicts):
                    failures = build_request(requirements, report).failed_requirements
            final_fail_count = len(failures)
            record: dict[str, object] = {
                "iteration": index,
                "application": str(current_app),
                "judge_run_id": judge_run_id,
                "fail_count": len(failures),
            }
            if not failures:
                iterations.append(record)
                status = "completed"
                break
            if index == config.max_repair_iterations:
                iterations.append(record)
                break
            request = RepairRequest(failed_requirements=failures)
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
            "final_fail_count": final_fail_count,
        }
        (output / "pipeline-summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        mlflow.log_dict(summary, "outputs/pipeline-summary.json")
        mlflow.log_metrics(
            {
                "repair_iterations": sum("repair_run_id" in item for item in iterations),
                "judge_iterations": len(iterations),
                "final_fail_count": final_fail_count,
                "completed": int(status == "completed"),
                "pipeline_seconds": perf_counter() - started,
            }
        )
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/repair-pipeline.yaml"))
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    requirements = (
        load_hints(args.requirements)
        if config.judge_mode == "recommend" and not config.use_cards
        else load_requirements(args.requirements)
    )
    if not args.spec.read_text(encoding="utf-8").strip():
        parser.error("Specification is empty")
    if not args.app.is_dir():
        parser.error("Application directory does not exist")
    if not args.execute:
        print(
            f"DRY RUN: {len(requirements)} requirements; "
            f"maximum repairs: {config.max_repair_iterations}; no key or model call."
        )
        return
    if args.executable is None or args.output is None:
        parser.error("--executable and --output are required with --execute")
    run_id = run(
        args.executable,
        args.config,
        args.spec,
        args.requirements,
        args.app,
        args.output,
        TrackingSettings(),
    )
    print(f"Repair pipeline completed. MLflow run: {run_id}; output: {args.output}")


if __name__ == "__main__":
    main()
