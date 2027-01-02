"""Run a bounded, sequential four-arm WebGen batch with durable progress."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.devai_smoke import committed_version
from decomp_judge.repair_coder import application_snapshot
from decomp_judge.webgen_ui_eval import UiEvalConfig, load_tasks


class BatchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: str
    task_ids: list[str] = Field(min_length=1)
    arms: list[str]


def save_progress(output: Path, state: dict[str, Any]) -> None:
    target = output / "progress.json"
    temporary = output / "progress.tmp"
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)


def reported_tokens(usage: dict[str, Any]) -> int | None:
    """Keep token usage unknown if a request did not report usage."""
    if usage["requests"] and usage["usage_events"] < usage["requests"]:
        return None
    return int(usage["total_tokens"])


def run_batch(
    config_path: Path,
    inputs: Path,
    dataset: Path,
    ui_config: Path,
    executable: Path,
    hashes: Path,
    output: Path,
    *,
    soft_seconds: float = 36000,
    hard_seconds: float = 43200,
    resume_000002: bool = False,
) -> None:
    """Stop starting stages at 10h; interrupt the active process tree at 12h."""
    config = BatchConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    if config.arms != ["baseline", "generic", "guided-no-cards", "guided-cards"]:
        raise ValueError("Unexpected comparison arms")
    if len(set(config.task_ids)) != len(config.task_ids):
        raise ValueError("Task IDs must be unique")
    if not 0 < soft_seconds < hard_seconds:
        raise ValueError("Invalid time limits")
    ui = UiEvalConfig.model_validate(yaml.safe_load(ui_config.read_text(encoding="utf-8")))
    if ui.max_steps != 12 or ui.parallel_apps != 1:
        raise ValueError("Batch requires UI max_steps=12 and parallel_apps=1")
    prepared = json.loads((inputs / "preparation.json").read_text(encoding="utf-8"))
    if prepared["task_ids"] != config.task_ids or prepared["arms"] != config.arms:
        raise ValueError("Prepared inputs do not match the batch configuration")
    if not dataset.is_file() or not executable.is_file():
        raise ValueError("Dataset or OpenCode executable is missing")
    if not os.environ.get("LITELLM_API_KEY", "").strip():
        raise ValueError("LITELLM_API_KEY is not available")
    frozen = json.loads(hashes.read_text(encoding="utf-8"))
    if frozen["dataset_sha256"] != prepared["dataset_sha256"]:
        raise ValueError("Prepared dataset does not match frozen hashes")
    for task_row in load_tasks(dataset, config.task_ids):
        spec_text = (inputs / "specifications" / f"{task_row.id}.txt").read_text(encoding="utf-8")
        if spec_text.strip() != task_row.instruction.strip() or not task_row.ui_instruct:
            raise ValueError(f"Specification or UI scenarios differ for {task_row.id}")
        for arm in config.arms:
            app = inputs / "inputs" / arm / f"task-{task_row.id}" / "app"
            if application_snapshot(app) != frozen["tasks"][task_row.id]["files"]:
                raise ValueError(f"Prepared application changed: {task_row.id} {arm}")
    commit, _ = committed_version(allow_untracked_under=(Path("results"),))
    frozen_ui_config = output / "ui-config.yaml"
    prior_elapsed = 0.0
    repaired_app: Path | None = None
    if resume_000002:
        state = json.loads((output / "progress.json").read_text(encoding="utf-8"))
        if (
            state["status"] != "stopped_on_error"
            or state["current"] != "pipeline/guided-no-cards/000002"
        ):
            raise ValueError("This continuation is only for the failed 000002 stage")
        if (
            state["soft_seconds"] != soft_seconds
            or state["hard_seconds"] != hard_seconds
            or state["tasks"] != config.task_ids
            or state["ui_config_sha256"] != sha256(ui_config.read_bytes()).hexdigest()
            or state["ui_dataset_sha256"] != sha256(dataset.read_bytes()).hexdigest()
            or state["task_config_sha256"] != sha256(config_path.read_bytes()).hexdigest()
            or sha256(frozen_ui_config.read_bytes()).hexdigest() != state["ui_config_sha256"]
        ):
            raise ValueError("Continuation inputs differ from the original run")
        repair = output / "pipelines/guided-no-cards/task-000002/iteration-00/repair"
        repaired_app = repair / "app"
        if application_snapshot(repaired_app) != json.loads(
            (repair / "manifest-after.json").read_text(encoding="utf-8")
        ):
            raise ValueError("Previously repaired application has changed")
        old_log = Path(state["records"][-1]["log"])
        prior_elapsed = max(
            0.0, old_log.stat().st_mtime - datetime.fromisoformat(state["started_utc"]).timestamp()
        )
        if prior_elapsed >= soft_seconds:
            raise ValueError("No active runtime remains in the original budget")
        archive = output / "progress-before-resume.json"
        with archive.open("x", encoding="utf-8") as handle:
            json.dump(state, handle, ensure_ascii=False, indent=2)
        state.update(
            status="running",
            previous_commit=state["commit"],
            commit=commit,
            resumed_utc=datetime.now(UTC).isoformat(),
            previous_active_seconds=prior_elapsed,
            resume_source=str(repaired_app),
        )
    else:
        output.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(ui_config, frozen_ui_config)
        state = {
            "status": "running",
            "commit": commit,
            "started_utc": datetime.now(UTC).isoformat(),
            "soft_seconds": soft_seconds,
            "hard_seconds": hard_seconds,
            "ui_max_steps": 12,
            "ui_retries": 2,
            "seed": 42,
            "ui_config_sha256": sha256(ui_config.read_bytes()).hexdigest(),
            "ui_dataset_sha256": sha256(dataset.read_bytes()).hexdigest(),
            "task_config_sha256": sha256(config_path.read_bytes()).hexdigest(),
            "tasks": config.task_ids,
            "records": [],
        }
    save_progress(output, state)
    started = time.monotonic()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env["SEED"] = "42"

    def invoke(module: str, args: list[str], name: str) -> bool:
        elapsed = prior_elapsed + time.monotonic() - started
        if elapsed >= soft_seconds:
            state.update(status="time_limit", current=name, elapsed_seconds=elapsed)
            save_progress(output, state)
            return False
        state["current"] = name
        save_progress(output, state)
        log = output / (name.replace("/", "-") + ".log")
        with log.open("x", encoding="utf-8") as handle:
            process = subprocess.Popen(
                [sys.executable, "-m", module, *args],
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=env,
            )
            try:
                code = process.wait(
                    timeout=max(1, hard_seconds - prior_elapsed - (time.monotonic() - started))
                )
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        capture_output=True,
                        check=False,
                    )
                else:
                    process.kill()
                process.wait()
                state["records"].append({"step": name, "status": "interrupted", "log": str(log)})
                state.update(status="hard_time_limit", current=name)
                save_progress(output, state)
                return False
        state["records"].append(
            {
                "step": name,
                "status": "completed" if code == 0 else "failed",
                "exit_code": code,
                "log": str(log),
            }
        )
        if code:
            state.update(status="stopped_on_error", current=name)
            save_progress(output, state)
            return False
        save_progress(output, state)
        return True

    for task in config.task_ids:
        spec = inputs / "specifications" / f"{task}.txt"
        for arm in config.arms:
            if resume_000002 and task == "000002" and arm in {"baseline", "generic"}:
                continue
            app = inputs / "inputs" / arm / f"task-{task}" / "app"
            if arm != "baseline":
                target = output / "pipelines" / arm / f"task-{task}"
                if arm == "generic":
                    module = "decomp_judge.generic_repair_pipeline"
                    args = ["--config", "configs/generic-repair-pipeline.yaml"]
                elif arm == "guided-no-cards":
                    module = "decomp_judge.repair_pipeline"
                    config_file = "configs/repair-pipeline-v6-no-cards.yaml"
                    if resume_000002 and task == "000002":
                        assert repaired_app is not None
                        app = repaired_app
                        target = output / "pipelines" / arm / "task-000002-resume-01"
                        config_file = "configs/repair-pipeline-v6-no-cards-resume-000002.yaml"
                    args = [
                        "--config",
                        config_file,
                        "--requirements",
                        "configs/empty-requirements.json",
                    ]
                else:
                    module = "decomp_judge.selected_repair_pipeline"
                    args = [
                        "--config",
                        "configs/selected-repair-pipeline-v6-recommend.yaml",
                        "--task",
                        f"webgen-{task}",
                    ]
                args += [
                    "--executable",
                    str(executable),
                    "--spec",
                    str(spec),
                    "--app",
                    str(app),
                    "--output",
                    str(target),
                    "--execute",
                ]
                step = f"pipeline/{arm}/{task}"
                if resume_000002 and task == "000002" and arm == "guided-no-cards":
                    step += "-resume-01"
                if not invoke(module, args, step):
                    return
                app = Path(
                    json.loads((target / "pipeline-summary.json").read_text(encoding="utf-8"))[
                        "final_application"
                    ]
                )
            mapping = output / f"apps-{arm}-{task}.json"
            mapping.write_text(json.dumps({task: str(app)}, ensure_ascii=False), encoding="utf-8")
            target = output / "ui" / arm / f"task-{task}"
            args = [
                "--config",
                str(frozen_ui_config),
                "--test-jsonl",
                str(dataset),
                "--apps",
                str(mapping),
                "--variant",
                f"{arm}-{task}",
                "--output",
                str(target),
            ]
            if not invoke("decomp_judge.webgen_ui_eval", args, f"ui/{arm}/{task}"):
                return
            original = json.loads(
                (target / f"task-{task}" / "app-result.json").read_text(encoding="utf-8")
            )
            initial_summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
            cases = {case["index"]: case for case in original["cases"]}
            attempts = [
                {
                    "run_id": initial_summary["run_id"],
                    "output": str(target),
                    "tokens": reported_tokens(original["usage"]),
                }
            ]
            for number in (1, 2):
                missing = [i for i, case in cases.items() if case["verdict"] is None]
                if not missing:
                    break
                retry = output / "ui-retries" / arm / f"task-{task}" / f"attempt-{number:02d}"
                retry_args = [
                    *args[:-1],
                    str(retry),
                    *sum((["--case-index", str(i)] for i in missing), []),
                ]
                if not invoke(
                    "decomp_judge.webgen_ui_eval", retry_args, f"ui-retry/{arm}/{task}/{number}"
                ):
                    return
                item = json.loads(
                    (retry / f"task-{task}" / "app-result.json").read_text(encoding="utf-8")
                )
                summary = json.loads((retry / "summary.json").read_text(encoding="utf-8"))
                attempts.append(
                    {
                        "run_id": summary["run_id"],
                        "output": str(retry),
                        "tokens": reported_tokens(item["usage"]),
                    }
                )
                for case in item["cases"]:
                    if case["verdict"] is not None:
                        cases[case["index"]] = case
            merged = {
                "case_count": len(cases),
                "cases": [cases[i] for i in sorted(cases)],
                "unevaluated_indices": [i for i, case in cases.items() if case["verdict"] is None],
                "attempts": attempts,
                "total_tokens": (
                    sum(a["tokens"] for a in attempts if a["tokens"] is not None)
                    if all(a["tokens"] is not None for a in attempts)
                    else None
                ),
            }
            (output / f"combined-ui-{arm}-{task}.json").write_text(
                json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    state.update(status="completed", elapsed_seconds=prior_elapsed + time.monotonic() - started)
    save_progress(output, state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "inputs", "dataset", "ui-config", "executable", "hashes", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--resume-000002", action="store_true")
    args = parser.parse_args()
    try:
        run_batch(
            args.config.resolve(),
            args.inputs.resolve(),
            args.dataset.resolve(),
            args.ui_config.resolve(),
            args.executable.resolve(),
            args.hashes.resolve(),
            args.output.resolve(),
            resume_000002=args.resume_000002,
        )
    except Exception as exc:
        path = args.output.resolve() / "progress.json"
        if path.is_file():
            state = json.loads(path.read_text(encoding="utf-8"))
            if state.get("status") == "running":
                state.update(status="stopped_on_error", error_type=type(exc).__name__)
                save_progress(args.output.resolve(), state)
        raise
    state = json.loads((args.output / "progress.json").read_text(encoding="utf-8"))
    if state["status"] in {"stopped_on_error", "hard_time_limit"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
