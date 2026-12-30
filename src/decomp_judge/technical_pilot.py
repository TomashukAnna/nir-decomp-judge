"""Prepare isolated and hash-checked inputs for a four-arm technical pilot."""

import argparse
import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.baseline_manifest import build_manifest
from decomp_judge.repair_coder import copy_application
from decomp_judge.webgen_batch import load_tasks


class PilotConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: str = Field(min_length=1)
    task_ids: list[str] = Field(min_length=1)
    arms: list[str]


def prepare(config_path: Path, apps_root: Path, hashes_path: Path, output: Path) -> None:
    """Prepare copies only; never contact a model or execute an application."""
    config = PilotConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    if config.arms != ["baseline", "generic", "guided-no-cards", "guided-cards"]:
        raise ValueError("Pilot must contain the four specified arms")
    frozen = json.loads(hashes_path.read_text(encoding="utf-8"))
    actual = build_manifest(apps_root)
    for field in (
        "format",
        "generation_commit",
        "dataset_sha256",
        "excluded",
        "tree_hash_rule",
        "tasks",
    ):
        if frozen.get(field) != actual[field]:
            raise ValueError(f"Baseline hash verification failed: {field}")
    tasks = load_tasks(apps_root / "dataset-source.jsonl", config.task_ids)
    output = output.resolve()
    if output.is_relative_to(apps_root.resolve()):
        raise ValueError("Pilot output must be outside baseline applications")
    output.mkdir(parents=True, exist_ok=False)
    specs = output / "specifications"
    specs.mkdir()
    for task in tasks:
        (specs / f"{task.id}.txt").write_text(task.instruction + "\n", encoding="utf-8")
        expected = actual["tasks"][task.id]["files"]
        for arm in config.arms:
            source = apps_root / f"task-{task.id}" / "app"
            target = output / "inputs" / arm / f"task-{task.id}" / "app"
            if copy_application(source, target) != expected:
                raise ValueError(f"Application changed while preparing {task.id}")
    (output / "preparation.json").write_text(
        json.dumps(
            {
                "status": "prepared",
                "dataset_sha256": actual["dataset_sha256"],
                "generation_commit": actual["generation_commit"],
                "task_ids": config.task_ids,
                "arms": config.arms,
                "baseline_hashes": str(hashes_path.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Prepared {len(tasks)} tasks x {len(config.arms)} arms: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--apps-root", type=Path, required=True)
    parser.add_argument("--hashes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.config, args.apps_root, args.hashes, args.output)


if __name__ == "__main__":
    main()
