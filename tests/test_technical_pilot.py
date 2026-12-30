"""Check reproducibility of the pilot without model calls."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from decomp_judge.baseline_manifest import build_manifest
from decomp_judge.technical_pilot import prepare


def test_pilot_copies_are_isolated_and_source_changes_are_detected(tmp_path: Path) -> None:
    root = tmp_path / "baseline"
    app = root / "task-000001" / "app"
    app.mkdir(parents=True)
    (app / "index.html").write_text("original", encoding="utf-8")
    (app / ".env").write_text("secret", encoding="utf-8")
    dataset = '{"id":"000001","instruction":"Make a page"}\n'
    (root / "dataset-source.jsonl").write_bytes(dataset.encode("utf-8"))
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "task_ids": ["000001"],
                "commit": "abc",
                "dataset_sha256": sha256(dataset.encode()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    hashes = tmp_path / "hashes.json"
    hashes.write_text(json.dumps(build_manifest(root)), encoding="utf-8")
    config = tmp_path / "pilot.yaml"
    config.write_text(
        "dataset: test\ntask_ids: ['000001']\n"
        "arms: [baseline, generic, guided-no-cards, guided-cards]\n",
        encoding="utf-8",
    )
    output = tmp_path / "pilot"
    prepare(config, root, hashes, output)
    for arm in ("baseline", "generic", "guided-no-cards", "guided-cards"):
        copied = output / "inputs" / arm / "task-000001" / "app"
        assert (copied / "index.html").read_text(encoding="utf-8") == "original"
        assert not (copied / ".env").exists()
    (output / "inputs" / "generic" / "task-000001" / "app" / "index.html").write_text("changed")
    assert (app / "index.html").read_text(encoding="utf-8") == "original"
    (app / "index.html").write_text("changed")
    with pytest.raises(ValueError, match="hash verification"):
        prepare(config, root, hashes, tmp_path / "another")
    assert not (tmp_path / "another").exists()
