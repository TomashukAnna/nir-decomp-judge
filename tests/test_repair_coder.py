"""Offline checks for the isolated Qwen repair-coder runner."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mlflow import MlflowClient
from pydantic import SecretStr

from decomp_judge import repair_coder
from decomp_judge.devai_smoke import TrackingSettings


@pytest.fixture
def inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    app = tmp_path / "source-app"
    (app / "src").mkdir(parents=True)
    (app / "src/app.txt").write_text("before\n", encoding="utf-8")
    (app / ".env").write_text("PRIVATE_SOURCE_MARKER\n", encoding="utf-8")
    (app / "node_modules").mkdir()
    (app / "node_modules/dependency.js").write_text("derived dependency\n", encoding="utf-8")
    specification = tmp_path / "specification.txt"
    specification.write_text("Implement a sample application.", encoding="utf-8")
    request = tmp_path / "repair-request.json"
    request.write_text(
        json.dumps(
            {
                "failed_requirements": [
                    {
                        "requirement_id": "R1",
                        "criteria": "Show a repaired page",
                        "reason": "The page is incomplete",
                        "evidence": [{"file": "src/app.txt", "line_start": 1, "line_end": 1}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return app, specification, request


def events() -> bytes:
    payload = [
        {"type": "step_start"},
        {
            "type": "tool_use",
            "part": {"tool": "edit", "state": {"status": "completed"}},
        },
        {"type": "text", "part": {"text": '{"summary":"Updated the page."}'}},
        {
            "type": "step_finish",
            "part": {"tokens": {"input": 10, "output": 20, "reasoning": 0, "total": 30}},
        },
    ]
    return "\n".join(json.dumps(row) for row in payload).encode()


def test_run_copies_source_and_records_changed_files(
    inputs: tuple[Path, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, specification, request = inputs
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        repair_coder, "committed_version", lambda **_kwargs: ("a" * 40, "test/repair")
    )
    monkeypatch.setattr(
        repair_coder,
        "Credentials",
        lambda: SimpleNamespace(litellm_api_key=SecretStr("offline-secret")),
    )

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if "--version" in command:
            return subprocess.CompletedProcess(command, 0, stdout=b"1.19.4\n")
        effective = json.loads(kwargs["env"]["OPENCODE_CONFIG_CONTENT"])
        assert effective["default_agent"] == "requirements-repairer"
        assert effective["permission"]["edit"] == "allow"
        assert effective["permission"]["*"] == "deny"
        assert kwargs["cwd"] == (tmp_path / "output/app").resolve()
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert "PRIVATE_SOURCE_MARKER" not in command[-1]
        (kwargs["cwd"] / "src/app.txt").write_text("after\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout=events(), stderr=b"offline-secret")

    monkeypatch.setattr(subprocess, "run", fake_run)
    tracking = TrackingSettings(
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        mlflow_experiment_name="repair-offline-test",
    )
    output = tmp_path / "output"
    run_id = repair_coder.run(
        tmp_path / "opencode.exe",
        root / "opencode.json",
        root / "configs/repair-coder.md",
        specification,
        request,
        app,
        output,
        repair_coder.RepairSettings(max_steps=4),
        tracking,
    )

    assert (app / "src/app.txt").read_text(encoding="utf-8") == "before\n"
    assert not (output / "app/.env").exists()
    assert not (output / "app/node_modules").exists()
    assert (output / "app/src/app.txt").read_text(encoding="utf-8") == "after\n"
    changes = json.loads((output / "changes.json").read_text(encoding="utf-8"))
    assert changes == [{"file": "src/app.txt", "change": "modified"}]
    result = json.loads((output / "repair-result.json").read_text(encoding="utf-8"))
    assert result["workspace"] == "app"
    saved = "\n".join(
        path.read_text(encoding="utf-8") for path in output.iterdir() if path.is_file()
    )
    assert "offline-secret" not in saved
    record = MlflowClient(tracking_uri=tracking.mlflow_tracking_uri).get_run(run_id)
    assert record.info.status == "FINISHED"
    assert record.data.metrics["changed_file_count"] == 1
    assert record.data.metrics["source_unchanged"] == 1


def test_repair_without_changes_fails(
    inputs: tuple[Path, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, specification, request = inputs
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        repair_coder, "committed_version", lambda **_kwargs: ("a" * 40, "test/repair")
    )
    monkeypatch.setattr(
        repair_coder,
        "Credentials",
        lambda: SimpleNamespace(litellm_api_key=SecretStr("offline-secret")),
    )

    def fake_run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if "--version" in command:
            return subprocess.CompletedProcess(command, 0, stdout=b"1.19.4\n")
        return subprocess.CompletedProcess(command, 0, stdout=events(), stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    output = tmp_path / "output"
    with pytest.raises(RuntimeError, match="Repair agent failed"):
        repair_coder.run(
            tmp_path / "opencode.exe",
            root / "opencode.json",
            root / "configs/repair-coder.md",
            specification,
            request,
            app,
            output,
            repair_coder.RepairSettings(max_steps=4),
            TrackingSettings(
                mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
                mlflow_experiment_name="repair-offline-test",
            ),
        )
    assert (output / "error.json").exists()
    assert (app / "src/app.txt").read_text(encoding="utf-8") == "before\n"


def test_dry_run_does_not_read_key_or_run_opencode(
    inputs: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    app, specification, request = inputs
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "repair_coder",
            "--spec",
            str(specification),
            "--repair-request",
            str(request),
            "--app",
            str(app),
        ],
    )

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Dry run must not read keys or run OpenCode")

    monkeypatch.setattr(repair_coder, "Credentials", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    repair_coder.main()
    assert "DRY RUN" in capsys.readouterr().out


def test_repair_request_rejects_duplicate_ids(tmp_path: Path) -> None:
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "failed_requirements": [
                    {"requirement_id": "R1", "criteria": "One", "reason": "One"},
                    {"requirement_id": "R1", "criteria": "Two", "reason": "Two"},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        repair_coder.load_repair_request(request)


def test_repair_request_preserves_functional_observation_evidence(tmp_path: Path) -> None:
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "failed_requirements": [
                    {
                        "requirement_id": "R1",
                        "criteria": "Show a repaired page",
                        "reason": "The page did not display the required control",
                        "evidence": [3],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = repair_coder.load_repair_request(request)
    assert loaded.failed_requirements[0].evidence == [3]
