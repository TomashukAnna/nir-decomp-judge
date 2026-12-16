"""Run a write-enabled OpenCode repair agent on an isolated application copy."""

import argparse
import json
import os
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlflow
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from decomp_judge.devai_smoke import Credentials, TrackingSettings, committed_version
from decomp_judge.judge_agent import collect_events
from decomp_judge.judge_validator import RequirementId
from decomp_judge.opencode_smoke import redact


class RepairSettings(BaseSettings):
    """Runtime limits for one repair attempt."""

    model_config = SettingsConfigDict(env_prefix="REPAIR_", env_file=None, extra="ignore")
    max_steps: int = Field(default=24, gt=0)
    timeout_seconds: float = Field(default=1200, gt=0)
    expected_version: str = "1.19.4"
    dataset: str = "WebGen-Bench"
    task: str = "unspecified"
    pr: str = "not-opened"


class RepairIssue(BaseModel):
    """One failed requirement supplied to the coding agent."""

    model_config = ConfigDict(extra="forbid")
    requirement_id: RequirementId
    criteria: StrictStr = Field(min_length=1)
    reason: StrictStr = Field(min_length=1)
    # Code-judge evidence is an object with a file and lines; functional evidence
    # is an observation index. Preserve either form for the coding agent.
    evidence: list[dict[str, object] | StrictInt] = Field(default_factory=list)

    @field_validator("reason")
    @classmethod
    def one_line_reason(cls, value: str) -> str:
        if "\n" in value or "\r" in value:
            raise ValueError("reason must be one line")
        return value


class RepairRequest(BaseModel):
    """Machine-readable hand-off from a judge to the repair agent."""

    model_config = ConfigDict(extra="forbid")
    failed_requirements: list[RepairIssue] = Field(min_length=1)

    @field_validator("failed_requirements")
    @classmethod
    def unique_ids(cls, value: list[RepairIssue]) -> list[RepairIssue]:
        ids = [(type(row.requirement_id), row.requirement_id) for row in value]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate requirement IDs in repair request")
        return value


def load_repair_request(path: Path) -> RepairRequest:
    """Load a strict repair request without accepting silent extra fields."""
    return RepairRequest.model_validate_json(path.read_text(encoding="utf-8"))


def application_snapshot(root: Path) -> dict[str, str]:
    """Hash source files relevant to a repair, excluding derived dependencies."""
    if not root.is_dir():
        raise ValueError("Application directory does not exist")
    files: dict[str, str] = {}
    ignored_parts = {".git", "node_modules", "__pycache__"}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if ignored_parts.intersection(relative.parts):
            continue
        if path.name == ".env" or path.name.startswith(".env."):
            continue
        if path.is_symlink():
            raise ValueError("Application symlinks are not supported")
        if path.is_file():
            files[relative.as_posix()] = sha256(path.read_bytes()).hexdigest()
    if not files:
        raise ValueError("Application directory is empty")
    return files


def copy_application(source: Path, target: Path) -> dict[str, str]:
    """Copy an application while excluding repository metadata and environment files."""
    source = source.resolve()
    target = target.resolve()
    if not source.is_dir():
        raise ValueError("Application directory does not exist")
    if target.exists():
        raise FileExistsError(f"Repair workspace already exists: {target}")
    if target.is_relative_to(source):
        raise ValueError("Repair workspace must be outside the source application")

    def ignore(_directory: str, names: list[str]) -> set[str]:
        return {
            name
            for name in names
            if name in {".git", "node_modules", "__pycache__"}
            or name == ".env"
            or name.startswith(".env.")
        }

    before = application_snapshot(source)
    shutil.copytree(source, target, ignore=ignore)
    if application_snapshot(target) != before:
        raise ValueError("Copied repair workspace differs from the source application")
    return before


def changed_files(before: dict[str, str], after: dict[str, str]) -> list[dict[str, str]]:
    """Report changes from hashes, including additions and deletions."""
    changes: list[dict[str, str]] = []
    for name in sorted(set(before) | set(after)):
        if name not in before:
            changes.append({"file": name, "change": "added"})
        elif name not in after:
            changes.append({"file": name, "change": "deleted"})
        elif before[name] != after[name]:
            changes.append({"file": name, "change": "modified"})
    return changes


def build_prompt(specification: str, request: RepairRequest, max_steps: int) -> str:
    """Build the task message while keeping the model's authority in its instruction file."""
    return (
        "SPECIFICATION\n"
        + specification
        + "\n\nREPAIR REQUEST\n"
        + request.model_dump_json(ensure_ascii=False)
        + "\n\nInspect and repair the current application directory using only permitted tools. "
        "Do not run commands. You have a budget of "
        + str(max_steps)
        + " agent iterations. Finish with the required JSON summary."
    )


def run(
    executable: Path,
    config_path: Path,
    instruction_path: Path,
    specification_path: Path,
    request_path: Path,
    source_app: Path,
    output: Path,
    settings: RepairSettings,
    tracking: TrackingSettings,
    *,
    nested: bool = False,
) -> str:
    """Copy, repair, and record one application version in MLflow."""
    specification = specification_path.read_text(encoding="utf-8")
    if not specification.strip():
        raise ValueError("Specification must not be empty")
    request = load_repair_request(request_path)
    source_app = source_app.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    if output.is_relative_to(source_app):
        raise ValueError("Output directory must be outside the source application")
    commit, branch = committed_version(allow_untracked_under=(Path("results"),))
    credential = Credentials().litellm_api_key
    if credential is None or not credential.get_secret_value().strip():
        raise ValueError("Set LITELLM_API_KEY before execution")
    key = credential.get_secret_value()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    instruction = instruction_path.read_text(encoding="utf-8")
    config["default_agent"] = "requirements-repairer"
    config["permission"] = {
        "*": "deny",
        "read": {"*": "allow", "*.env": "deny", "*.env.*": "deny"},
        "glob": "allow",
        "grep": "allow",
        "edit": "allow",
        "external_directory": "deny",
    }
    config["agent"] = {
        "requirements-repairer": {
            "mode": "primary",
            "temperature": 0,
            "steps": settings.max_steps,
            "prompt": instruction,
        }
    }
    if config["provider"]["lab"]["options"]["apiKey"] != "{env:LITELLM_API_KEY}":
        raise ValueError("Provider key must reference LITELLM_API_KEY")
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / "app"
    before = copy_application(source_app, workspace)
    prompt = build_prompt(specification, request, settings.max_steps)
    env = {name: value for name, value in os.environ.items() if not name.startswith("OPENCODE_")}
    env.update(LITELLM_API_KEY=key, OPENCODE_CONFIG_CONTENT=json.dumps(config))
    for name in ("CONFIG", "DATA", "CACHE", "STATE"):
        env[f"XDG_{name}_HOME"] = str((output / "runtime" / name.lower()).resolve())
    for flag in (
        "PROJECT_CONFIG",
        "AUTOUPDATE",
        "MODELS_FETCH",
        "CLAUDE_CODE",
        "EXTERNAL_SKILLS",
        "DEFAULT_PLUGINS",
        "LSP_DOWNLOAD",
    ):
        env[f"OPENCODE_DISABLE_{flag}"] = "1"
    executable = executable.resolve()
    mlflow.set_tracking_uri(tracking.mlflow_tracking_uri)
    mlflow.set_experiment(tracking.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{branch}-repair-coder", nested=nested) as active:
        run_id = str(active.info.run_id)

        def save(name: str, value: str) -> None:
            safe = redact(value, key)
            (output / name).write_text(safe, encoding="utf-8")
            mlflow.log_text(safe, name)

        mlflow.set_tags(
            {
                "stage": "repair",
                "dataset": settings.dataset,
                "model_family": "opencode-repair-agent",
                "pr": settings.pr,
                "commit": commit,
                "task": settings.task,
                "mlflow.note.content": (
                    "Qwen repair attempt in an isolated copy. The agent may read, search and edit "
                    "only that copy; shell, tests and network are denied."
                ),
            }
        )
        mlflow.log_params(
            {
                "model": config["model"],
                "temperature": 0,
                "max_steps": settings.max_steps,
                "seed": tracking.seed,
                "seed_applied_to_model": False,
                "timeout_seconds": settings.timeout_seconds,
                "config_path": str(config_path),
                "instruction_path": str(instruction_path),
            }
        )
        save(
            "run.json",
            json.dumps(
                {
                    "run_id": run_id,
                    "commit": commit,
                    "seed": tracking.seed,
                    "task": settings.task,
                    "dataset": settings.dataset,
                    "model": config["model"],
                    "temperature": 0,
                    "max_steps": settings.max_steps,
                },
                indent=2,
            ),
        )
        save("config.json", json.dumps(config, ensure_ascii=False, indent=2))
        save("instruction.md", instruction)
        save("prompt.txt", prompt)
        save("repair-request.json", request.model_dump_json(indent=2))
        save("manifest-before.json", json.dumps(before, indent=2))
        started = perf_counter()
        try:
            version = (
                subprocess.run(
                    [str(executable), "--version"],
                    env=env,
                    capture_output=True,
                    check=True,
                    timeout=30,
                )
                .stdout.decode()
                .strip()
            )
            if version != settings.expected_version:
                raise ValueError(f"Expected OpenCode {settings.expected_version}, got {version}")
            mlflow.log_param("opencode_version", version)
            process = subprocess.run(
                [
                    str(executable),
                    "--pure",
                    "run",
                    "--format",
                    "json",
                    "--agent",
                    "requirements-repairer",
                    "--dir",
                    str(workspace),
                    prompt,
                ],
                cwd=workspace,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=settings.timeout_seconds,
            )
            stdout = process.stdout.decode("utf-8", errors="replace")
            stderr = process.stderr.decode("utf-8", errors="replace")
            save("raw-output.jsonl", stdout)
            save("stderr.txt", stderr)
            events = collect_events(stdout)
            save("trace.json", json.dumps(events["tools"], ensure_ascii=False, indent=2))
            save("tokens.json", json.dumps(events["tokens"], indent=2))
            save("raw-response.txt", events["raw_response"])
            after = application_snapshot(workspace)
            changes = changed_files(before, after)
            save("manifest-after.json", json.dumps(after, indent=2))
            save("changes.json", json.dumps(changes, ensure_ascii=False, indent=2))
            mlflow.log_metrics(
                {
                    "changed_file_count": len(changes),
                    "completed_steps": events["step_count"],
                    **{
                        f"tokens_{name}": value
                        for name, value in events["tokens"]["totals"].items()
                    },
                }
            )
            if process.returncode or events["errors"]:
                raise ValueError("OpenCode returned an error; inspect raw output")
            if not events["raw_response"].strip():
                raise ValueError("Repair agent returned no final response")
            if not changes:
                raise ValueError("Repair agent did not change the copied application")
            if application_snapshot(source_app) != before:
                raise ValueError("Source application changed during repair")
            save(
                "repair-result.json",
                json.dumps(
                    {
                        "changed_files": changes,
                        "agent_response": events["raw_response"],
                        "workspace": "app",
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )
        except subprocess.TimeoutExpired as exc:
            save("raw-output.jsonl", (exc.stdout or b"").decode("utf-8", errors="replace"))
            save("stderr.txt", (exc.stderr or b"").decode("utf-8", errors="replace"))
            save("error.json", json.dumps({"error_type": "TimeoutExpired"}))
            raise RuntimeError(f"Repair agent timed out; run {run_id}") from None
        except Exception as exc:
            save("error.json", json.dumps({"error_type": type(exc).__name__, "detail": str(exc)}))
            raise RuntimeError(f"Repair agent failed; see {output}; MLflow run {run_id}") from None
        finally:
            seconds = perf_counter() - started
            source_unchanged = application_snapshot(source_app) == before
            save(
                "timing.json",
                json.dumps(
                    {"session_seconds": seconds, "source_unchanged": source_unchanged}, indent=2
                ),
            )
            mlflow.log_metrics(
                {"session_seconds": seconds, "source_unchanged": int(source_unchanged)}
            )
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--config", type=Path, default=Path("opencode.json"))
    parser.add_argument("--instruction", type=Path, default=Path("configs/repair-coder.md"))
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--repair-request", type=Path, required=True)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    request = load_repair_request(args.repair_request)
    source = application_snapshot(args.app)
    if not args.spec.read_text(encoding="utf-8").strip():
        parser.error("Specification is empty")
    if not args.execute:
        print(
            f"DRY RUN: {len(request.failed_requirements)} failed requirements, "
            f"{len(source)} files; no key or model call."
        )
        return
    if args.executable is None or args.output is None:
        parser.error("--executable and --output are required with --execute")
    settings = RepairSettings()
    if args.max_steps is not None:
        settings = RepairSettings.model_validate(
            {**settings.model_dump(), "max_steps": args.max_steps}
        )
    run_id = run(
        args.executable,
        args.config,
        args.instruction,
        args.spec,
        args.repair_request,
        args.app,
        args.output,
        settings,
        TrackingSettings(),
    )
    print(f"Repair completed. MLflow run: {run_id}; application: {args.output / 'app'}")


if __name__ == "__main__":
    main()
