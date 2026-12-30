"""Create and verify reproducible hashes for generated baseline applications."""

import argparse
import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from decomp_judge.repair_coder import application_snapshot


def build_manifest(root: Path) -> dict[str, Any]:
    """Use the same exclusions as the repair workspace copy."""
    root = root.resolve()
    source = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    task_ids = source["task_ids"]
    if not isinstance(task_ids, list) or not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError("Manifest task IDs must be a nonempty unique list")
    tasks: dict[str, Any] = {}
    for task in task_ids:
        if not isinstance(task, str) or len(task) != 6 or not task.isascii() or not task.isdigit():
            raise ValueError("Invalid task ID")
        app = root / f"task-{task}" / "app"
        files = application_snapshot(app)
        canonical = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        tasks[task] = {
            "tree_sha256": sha256(canonical.encode("utf-8")).hexdigest(),
            "file_count": len(files),
            "files": files,
        }
    dataset_hash = sha256((root / "dataset-source.jsonl").read_bytes()).hexdigest()
    if dataset_hash != source["dataset_sha256"]:
        raise ValueError("Dataset hash differs from the generation manifest")
    return {
        "format": "decomp-judge-baseline-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "generation_commit": source["commit"],
        "dataset_sha256": dataset_hash,
        "excluded": [".git", "node_modules", "__pycache__", ".env", ".env.*"],
        "tree_hash_rule": (
            "sha256 of UTF-8 compact sorted JSON mapping relative paths to file SHA-256"
        ),
        "tasks": tasks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apps-root", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--verify", type=Path)
    args = parser.parse_args()
    manifest = build_manifest(args.apps_root)
    if args.verify:
        expected = json.loads(args.verify.read_text(encoding="utf-8"))
        for field in (
            "format",
            "generation_commit",
            "dataset_sha256",
            "excluded",
            "tree_hash_rule",
        ):
            if expected.get(field) != manifest[field]:
                raise ValueError(f"Baseline metadata differs: {field}")
        if expected.get("tasks") != manifest["tasks"]:
            old = expected.get("tasks", {})
            changed = sorted(
                k
                for k in set(old) | set(manifest["tasks"])
                if old.get(k) != manifest["tasks"].get(k)
            )
            raise ValueError(f"Baseline applications differ: {', '.join(changed)}")
        print(f"Verified {len(manifest['tasks'])} applications: {args.verify}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(f"Hashed {len(manifest['tasks'])} applications: {args.output}")


if __name__ == "__main__":
    main()
