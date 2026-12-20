"""Run the selected repair pipeline for a named subset of WebGen applications."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import cast

import mlflow
import yaml
from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.devai_smoke import TrackingSettings, committed_version
from decomp_judge.selected_repair_pipeline import run as run_selected_pipeline


class WebGenBatchConfig(BaseModel):
    """Non-secret settings shared by every task in one batch."""

    model_config = ConfigDict(extra="forbid")

    selected_pipeline_config: Path
    dataset: str = Field(min_length=1)
    pr: str = Field(min_length=1)


class WebGenTask(BaseModel):
    """The two fields needed from one pinned WebGen JSONL row."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(pattern=r"^\d{6}$")
    instruction: str = Field(min_length=1)


def load_config(path: Path) -> WebGenBatchConfig:
    """Load a strict batch configuration."""
    return WebGenBatchConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_tasks(path: Path, identifiers: list[str]) -> list[WebGenTask]:
    """Read requested tasks by WebGen ID while preserving requested order."""
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("Task IDs must be nonempty and unique")
    rows = [
        WebGenTask.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {row.id: row for row in rows}
    unknown = [identifier for identifier in identifiers if identifier not in by_id]
    if unknown:
        raise ValueError(f"Task IDs not found in source JSONL: {unknown}")
    return [by_id[identifier] for identifier in identifiers]


def run(
    executable: Path,
    config_path: Path,
    test_jsonl: Path,
    apps_root: Path,
    task_ids: list[str],
    output: Path,
    tracking: TrackingSettings,
) -> str:
    """Run selected repair sequentially and preserve a row for every requested task."""
    config = load_config(config_path)
    tasks = load_tasks(test_jsonl, task_ids)
    apps_root = apps_root.resolve()
    output = output.resolve()
    if not apps_root.is_dir():
        raise ValueError(f"Application root does not exist: {apps_root}")
    if output.is_relative_to(apps_root):
        raise ValueError("Output directory must be outside generated applications")
    commit, branch = committed_version(allow_untracked_under=(Path("results"),))
    try:
        output.mkdir(parents=True)
    except FileExistsError as exc:
        raise FileExistsError(f"Refusing to overwrite: {output}") from exc
    specifications = output / "specifications"
    specifications.mkdir()
    config_text = config_path.read_text(encoding="utf-8")
    source_text = test_jsonl.read_text(encoding="utf-8")
    mlflow.set_tracking_uri(tracking.mlflow_tracking_uri)
    mlflow.set_experiment(tracking.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{branch}-webgen-selected-repair-batch") as active:
        run_id = str(active.info.run_id)
        mlflow.set_tags(
            {
                "stage": "ablation",
                "dataset": config.dataset,
                "model_family": "qwen-selector,qwen-judge,qwen-repair",
                "pr": config.pr,
                "commit": commit,
                "task": f"batch:{','.join(task_ids)}",
                "mlflow.note.content": (
                    "Sequential WebGen batch. Each task has a nested selected-repair run; "
                    "failures are recorded and do not stop later requested tasks."
                ),
            }
        )
        mlflow.log_params(
            {
                "commit": commit,
                "seed": tracking.seed,
                "task_count": len(tasks),
                "selected_pipeline_config": str(config.selected_pipeline_config),
                "test_jsonl_sha256": sha256(source_text.encode("utf-8")).hexdigest(),
            }
        )
        mlflow.log_text(config_text, "inputs/config.yaml")
        mlflow.log_text(source_text, "inputs/test.jsonl")
        started = perf_counter()
        records: list[dict[str, object]] = []
        for task in tasks:
            specification_path = specifications / f"{task.id}.txt"
            specification_path.write_text(task.instruction + "\n", encoding="utf-8")
            app = apps_root / f"task-{task.id}" / "app"
            record: dict[str, object] = {
                "webgen_id": task.id,
                "specification": str(specification_path),
                "application": str(app),
            }
            try:
                child_run_id = run_selected_pipeline(
                    executable,
                    config.selected_pipeline_config,
                    specification_path,
                    app,
                    output / "tasks" / f"task-{task.id}",
                    f"webgen-{task.id}",
                    tracking,
                    nested=True,
                )
                child_summary = json.loads(
                    (output / "tasks" / f"task-{task.id}" / "pipeline-summary.json").read_text(
                        encoding="utf-8"
                    )
                )
                record.update(
                    {
                        "status": "completed",
                        "run_id": child_run_id,
                        "selected_requirement_count": child_summary["selected_requirement_count"],
                        "final_fail_count": child_summary["final_fail_count"],
                        "repair_status": child_summary["repair_status"],
                    }
                )
            except Exception as exc:
                record.update(
                    {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:2000],
                    }
                )
            records.append(record)
        completed = [record for record in records if record["status"] == "completed"]
        selected_counts = [
            float(cast(int, record["selected_requirement_count"])) for record in completed
        ]
        summary = {
            "run_id": run_id,
            "commit": commit,
            "config_path": str(config_path),
            "seed": tracking.seed,
            "task_ids": task_ids,
            "records": records,
        }
        (output / "batch-summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        mlflow.log_dict(summary, "outputs/batch-summary.json")
        mlflow.log_metrics(
            {
                "requested_tasks": float(len(tasks)),
                "completed_tasks": float(len(completed)),
                "failed_tasks": float(len(tasks) - len(completed)),
                "mean_selected_requirement_count": (
                    sum(selected_counts) / len(selected_counts) if selected_counts else 0.0
                ),
                "batch_seconds": perf_counter() - started,
            }
        )
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/webgen-batch.yaml"))
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--apps-root", type=Path, required=True)
    parser.add_argument("--task-id", action="append", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    tasks = load_tasks(args.test_jsonl, args.task_id)
    if not args.apps_root.is_dir():
        parser.error("Application root does not exist")
    if not args.execute:
        print(f"DRY RUN: {len(tasks)} WebGen tasks; no key or model call.")
        return
    if args.executable is None or args.output is None:
        parser.error("--executable and --output are required with --execute")
    run_id = run(
        args.executable,
        args.config,
        args.test_jsonl,
        args.apps_root,
        args.task_id,
        args.output,
        TrackingSettings(),
    )
    print(f"WebGen batch completed. MLflow run: {run_id}; output: {args.output}")


if __name__ == "__main__":
    main()
