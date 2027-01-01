"""Independent WebGen-style UI evaluation of generated applications.

Each application is copied, started on a free port and explored by a browser agent, in the
spirit of WebGen-Bench's WebVoyager evaluation: for every `ui_instruct` test case the agent
sees a screenshot plus a numbered list of interactive elements, acts step by step and ends
with YES / PARTIAL / NO against the expected result. Accuracy = (YES + 0.5 * PARTIAL) / cases.
The agent never reads source code, so its verdict does not depend on any judge's checklist.
"""

import argparse
import base64
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import mlflow
import yaml
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.devai_smoke import TrackingSettings, committed_version
from decomp_judge.selector_usage import TokenUsage

Verdict = Literal["YES", "PARTIAL", "NO"]
SCORES: dict[str, float] = {"YES": 1.0, "PARTIAL": 0.5, "NO": 0.0}


class UiEvalConfig(BaseModel):
    """Non-secret settings for one evaluation batch."""

    model_config = ConfigDict(extra="forbid")

    api_base: str = Field(min_length=1)
    model: str = Field(min_length=1)
    max_steps: int = Field(default=12, ge=1)
    max_tokens: int = Field(default=4096, gt=0)
    request_timeout_seconds: float = Field(default=300, gt=0)
    request_attempts: int = Field(default=3, ge=1)
    startup_timeout_seconds: float = Field(default=90, gt=0)
    install_timeout_seconds: float = Field(default=600, gt=0)
    viewport_width: int = Field(default=1280, gt=0)
    viewport_height: int = Field(default=800, gt=0)
    max_elements: int = Field(default=60, gt=0)
    page_text_chars: int = Field(default=2500, gt=0)
    parallel_apps: int = Field(default=2, ge=1)
    node_bin: Path
    browser_channel: str | None = None
    # Generated apps get their own interpreter so their requirements never touch this project.
    app_python: Path
    dataset: str = Field(min_length=1)
    pr: str = Field(min_length=1)


class UiCase(BaseModel):
    model_config = ConfigDict(extra="ignore")

    task: str
    expected_result: str


class UiTask(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    instruction: str
    ui_instruct: list[UiCase]


class CaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int
    task: str
    expected_result: str
    verdict: Verdict | None
    reason: str
    steps: int
    error: str | None = None


# --------------------------------------------------------------------------- app launching


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _stop_process(process: subprocess.Popen[bytes]) -> None:
    """Stop an app server without relying on POSIX-only process-group APIs."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False
        )
        process.wait(timeout=10)
        return
    kill_group = getattr(os, "killpg", None)
    try:
        if kill_group is None:
            process.terminate()
        else:
            kill_group(process.pid, signal.SIGTERM)
        process.wait(timeout=10)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        with suppress(ProcessLookupError):
            if kill_group is None:
                process.kill()
            else:
                kill_group(process.pid, getattr(signal, "SIGKILL", signal.SIGTERM))


def _responds(port: int) -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{port}/", timeout=3):
            return True
    except HTTPError:
        return True  # the server answered, even if with an error page
    except (URLError, OSError):
        return False


def _listening_ports(pids: set[int]) -> set[int]:
    """Ports the started process tree listens on, found through `ss`."""
    if os.name == "nt":
        output = subprocess.run(
            ["netstat", "-ano", "-p", "tcp"], capture_output=True, text=True, check=False
        ).stdout
        return {
            int(parts[1].rsplit(":", 1)[1])
            for line in output.splitlines()
            if len(parts := line.split()) >= 5
            and parts[3] == "LISTENING"
            and parts[4].isdigit()
            and int(parts[4]) in pids
            and parts[1].rsplit(":", 1)[1].isdigit()
        }
    try:
        output = subprocess.run(
            ["ss", "-ltnpH"], capture_output=True, text=True, timeout=10, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    ports = set()
    for line in output.splitlines():
        found = [int(pid) for pid in re.findall(r"pid=(\d+)", line)]
        if any(pid in pids for pid in found):
            match = re.search(r":(\d+)\s", line.split()[3] + " ")
            if match:
                ports.add(int(match.group(1)))
    return ports


def _process_tree(root: int) -> set[int]:
    pids = {root}
    if os.name == "nt":
        command = (
            "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId "
            "| ConvertTo-Json -Compress"
        )
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            return pids
        rows = json.loads(result.stdout or "[]")
        rows = rows if isinstance(rows, list) else [rows]
        changed = True
        while changed:
            before = len(pids)
            pids.update(int(row["ProcessId"]) for row in rows if row["ParentProcessId"] in pids)
            changed = len(pids) != before
        return pids
    try:
        output = subprocess.run(
            ["ps", "-o", "pid=,ppid=", "-e"], capture_output=True, text=True, check=False
        ).stdout
    except OSError:
        return pids
    children: dict[int, list[int]] = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) == 2:
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    stack = [root]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in pids:
                pids.add(child)
                stack.append(child)
    return pids


def _python_entry(app: Path) -> Path | None:
    for name in ("app.py", "main.py", "server.py", "run.py", "manage.py"):
        if (app / name).is_file():
            return app / name
    scripts = sorted(app.glob("*.py"))
    for script in scripts:
        text = script.read_text(encoding="utf-8", errors="ignore")
        if "__main__" in text and re.search(r"flask|fastapi|http\.server|uvicorn", text):
            return script
    return None


def _node_entry(app: Path) -> Path | None:
    """Find a Node server that ships without a package.json."""
    for name in ("server.js", "app.js", "index.js", "main.js"):
        script = app / name
        if script.is_file() and re.search(
            r"createServer\s*\(|\bexpress\s*\(",
            script.read_text(encoding="utf-8", errors="ignore"),
        ):
            return script
    return None


def _static_root(app: Path) -> Path | None:
    for candidate in (app, app / "public", app / "dist", app / "static"):
        if (candidate / "index.html").is_file():
            return candidate
    found = sorted(app.rglob("index.html"), key=lambda p: len(p.parts))
    return found[0].parent if found else None


def launch_command(app: Path, config: UiEvalConfig, port: int) -> tuple[list[str], str]:
    """Pick how to start the application; returns the command and its kind."""
    node_dir = config.node_bin.resolve().parent
    install_env = {k: v for k, v in os.environ.items() if k != "LITELLM_API_KEY"}
    install_env["PATH"] = f"{node_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    package = app / "package.json"
    if package.is_file():
        data = json.loads(package.read_text(encoding="utf-8"))
        if data.get("dependencies") or data.get("devDependencies"):
            subprocess.run(
                [
                    str(node_dir / ("npm.cmd" if os.name == "nt" else "npm")),
                    "install",
                    "--no-audit",
                    "--no-fund",
                    "--silent",
                ],
                cwd=app,
                env=install_env,
                check=True,
                timeout=config.install_timeout_seconds,
                capture_output=True,
            )
        start = data.get("scripts", {}).get("start")
        if start:
            return [
                str(node_dir / ("npm.cmd" if os.name == "nt" else "npm")),
                "start",
                "--silent",
            ], "node"
        main = data.get("main", "server.js")
        return [str(config.node_bin.resolve()), main], "node"
    entry = _python_entry(app)
    if entry is not None:
        requirements = app / "requirements.txt"
        if requirements.is_file() and re.search(
            r"^\s*[A-Za-z]", requirements.read_text(encoding="utf-8"), re.MULTILINE
        ):
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(config.app_python.absolute()),
                    "-q",
                    "-r",
                    str(requirements),
                ],
                check=True,
                env=install_env,
                timeout=config.install_timeout_seconds,
                capture_output=True,
            )
        return [str(config.app_python.absolute()), entry.name], "python"
    node_entry = _node_entry(app)
    if node_entry is not None:
        return [str(config.node_bin.resolve()), node_entry.name], "node"
    root = _static_root(app)
    if root is None:
        raise ValueError("No launchable entry point found")
    return [
        str(config.app_python.absolute()),
        "-m",
        "http.server",
        str(port),
        "--bind",
        "127.0.0.1",
        "--directory",
        str(root),
    ], "static"


@contextmanager
def running_app(source: Path, config: UiEvalConfig, workdir: Path) -> Iterator[tuple[str, str]]:
    """Copy the application, start it and yield its base URL and launch kind."""
    app = workdir / "app"
    shutil.copytree(
        source, app, ignore=shutil.ignore_patterns("node_modules", ".git", "__pycache__")
    )
    # Do not let one generated project's dependencies change the evaluator's environment.
    if not (app / "package.json").is_file() and _python_entry(app) is not None:
        app_env = workdir / "python-env"
        env = {k: v for k, v in os.environ.items() if k != "LITELLM_API_KEY"}
        subprocess.run(
            ["uv", "venv", "--python", str(config.app_python.resolve()), str(app_env)],
            env=env,
            check=True,
            timeout=config.install_timeout_seconds,
            capture_output=True,
        )
        python = app_env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        config = config.model_copy(update={"app_python": python})
    port = _free_port()
    command, kind = launch_command(app, config, port)
    node_dir = config.node_bin.resolve().parent
    env = {
        **os.environ,
        "PORT": str(port),
        "FLASK_RUN_PORT": str(port),
        "HOST": "127.0.0.1",
        "PATH": f"{node_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        "PYTHONUNBUFFERED": "1",
    }
    env.pop("LITELLM_API_KEY", None)
    log = (workdir / "server.log").open("w", encoding="utf-8")
    process = subprocess.Popen(
        command, cwd=app, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    try:
        deadline = time.monotonic() + config.startup_timeout_seconds
        url = None
        while time.monotonic() < deadline and url is None:
            if process.poll() is not None:
                break
            # Only ports owned by this process tree count: parallel apps may share defaults.
            owned = _listening_ports(_process_tree(process.pid))
            candidates = [port] if port in owned else []
            candidates += sorted(owned - {port})
            for candidate in dict.fromkeys(candidates):
                if _responds(candidate):
                    url = f"http://127.0.0.1:{candidate}/"
                    break
            if url is None:
                time.sleep(1)
        if url is None:
            tail = (workdir / "server.log").read_text(encoding="utf-8", errors="ignore")[-1500:]
            raise RuntimeError(f"Application did not start ({kind}): {tail}")
        yield url, kind
    finally:
        _stop_process(process)
        log.close()


@contextmanager
def _launch_with_retry(
    source: Path, config: UiEvalConfig, workdir: Path, attempts: int = 4
) -> Iterator[tuple[str, str]]:
    """Retry startup: apps with a hard-coded port fail while a parallel app holds it."""
    for attempt in range(attempts):
        target = workdir / f"attempt-{attempt}"
        target.mkdir()
        try:
            context = running_app(source, config, target)
            launched = context.__enter__()
        except RuntimeError:
            if attempt + 1 == attempts:
                raise
            time.sleep(60)
            continue
        try:
            yield launched
        finally:
            context.__exit__(None, None, None)
        return


# --------------------------------------------------------------------------- browser agent

_MARK_ELEMENTS_JS = """
(maxElements) => {
  document.querySelectorAll('[data-ui-eval-id]').forEach(e => e.removeAttribute('data-ui-eval-id'));
  const sel = 'a,button,input,select,textarea,[role=button],[role=link],[role=tab],' +
              '[role=checkbox],[role=menuitem],[onclick],[contenteditable=true],label,summary';
  const out = [];
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect();
    const st = getComputedStyle(el);
    if (r.width < 2 || r.height < 2) continue;
    if (st.visibility === 'hidden' || st.display === 'none') continue;
    if (r.bottom < 0 || r.top > window.innerHeight) continue;
    if (r.right < 0 || r.left > window.innerWidth) continue;
    const id = out.length;
    el.setAttribute('data-ui-eval-id', String(id));
    let text = (el.innerText || el.value || el.getAttribute('aria-label') ||
                el.getAttribute('placeholder') || el.getAttribute('title') || '').trim();
    text = text.replace(/\\s+/g, ' ').slice(0, 80);
    const tag = el.tagName.toLowerCase();
    const type = el.getAttribute('type') || '';
    let extra = '';
    if (tag === 'select') extra = ' options=' + JSON.stringify(
        [...el.options].slice(0, 15).map(o => o.text.trim()));
    if (type === 'checkbox' || type === 'radio') extra = el.checked ? ' checked' : ' unchecked';
    out.push(`[${id}] <${tag}${type ? ' type=' + type : ''}> ${JSON.stringify(text)}${extra}`);
    if (out.length >= maxElements) break;
  }
  return out;
}
"""

SYSTEM_PROMPT = """You are a careful QA tester operating a web application in a real browser.
You must check ONE test case and decide whether the application behaves as expected.

Each turn you get: the test case, the expected result, a screenshot of the current viewport,
the URL, the visible page text and a numbered list of interactive elements.
Reply with ONE JSON object only, no Markdown:
{"thought": "<short reasoning>", "action": "<action>", ...}
Actions:
- {"action": "click", "id": N}
- {"action": "type", "id": N, "text": "...", "submit": false}   (clears the field first)
- {"action": "select", "id": N, "option": "<visible option text>"}
- {"action": "scroll", "direction": "down" | "up"}
- {"action": "back"}
- {"action": "wait"}
- {"action": "answer", "verdict": "YES" | "PARTIAL" | "NO", "reason": "<one sentence>"}
Rules: perform the test case yourself through the UI, invent realistic input data when needed,
judge only what you actually observe. YES = the expected result is fully observed; PARTIAL =
partly observed or with notable defects; NO = missing, broken or contradicting. Answer as soon
as you have enough evidence. Never answer YES without having observed the result."""


def _image_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _parse_action(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in reply")
    value = json.loads(text[start : end + 1])
    if not isinstance(value, dict) or "action" not in value:
        raise ValueError("reply has no action")
    return value


class UiAgent:
    """Model client with retry and token accounting shared by all cases of one app."""

    def __init__(self, config: UiEvalConfig) -> None:
        key = os.environ.get("LITELLM_API_KEY", "").strip()
        if not key:
            raise ValueError("LITELLM_API_KEY must be set")
        self._client = OpenAI(
            base_url=config.api_base,
            api_key=key,
            timeout=config.request_timeout_seconds,
            max_retries=0,
        )
        self._config = config
        self.usage = TokenUsage()

    def ask(self, messages: list[dict[str, Any]]) -> str:
        last: Exception | None = None
        for attempt in range(self._config.request_attempts):
            try:
                self.usage.requests += 1
                response = self._client.chat.completions.create(
                    model=self._config.model,
                    temperature=0,
                    max_tokens=self._config.max_tokens,
                    messages=messages,  # type: ignore[arg-type]
                )
                self.usage.record_response(response.usage)
                return response.choices[0].message.content or ""
            except Exception as exc:  # network and provider errors are retried
                last = exc
                self.usage.retries += 1
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"Model request failed: {last}")


def run_case(
    page: Any, agent: UiAgent, url: str, case: UiCase, config: UiEvalConfig, trace: list[Any]
) -> tuple[Verdict, str, int]:
    """Drive one test case; returns verdict, reason and steps used."""
    page.goto(url, wait_until="load", timeout=30000)
    history: list[str] = []
    for step in range(1, config.max_steps + 1):
        with suppress(Exception):
            page.wait_for_load_state("load", timeout=10000)
        elements = page.evaluate(_MARK_ELEMENTS_JS, config.max_elements)
        text = page.evaluate("() => (document.body ? document.body.innerText : '')")
        text = re.sub(r"\s+", " ", text)[: config.page_text_chars]
        screenshot = page.screenshot(type="png")
        final = step == config.max_steps
        prompt = (
            f"TEST CASE: {case.task}\nEXPECTED RESULT: {case.expected_result}\n"
            f"STEP {step}/{config.max_steps}"
            + (" (LAST STEP: you must answer now)" if final else "")
            + f"\nURL: {page.url}\nPREVIOUS ACTIONS:\n"
            + ("\n".join(history[-8:]) or "(none)")
            + f"\nVISIBLE TEXT: {text}\nINTERACTIVE ELEMENTS:\n"
            + ("\n".join(elements) or "(none)")
        )
        reply = agent.ask(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": _image_url(screenshot)}},
                    ],
                },
            ]
        )
        try:
            action = _parse_action(reply)
        except (ValueError, json.JSONDecodeError) as exc:
            history.append(f"{step}: invalid reply ({exc})")
            trace.append({"step": step, "reply": reply[-2000:], "error": str(exc)})
            continue
        trace.append({"step": step, "url": page.url, "action": action})
        kind = action.get("action")
        if kind == "answer":
            verdict = str(action.get("verdict", "")).upper()
            if verdict not in SCORES:
                raise ValueError("Invalid model verdict")
            reason = str(action.get("reason") or action.get("thought") or "")
            return verdict, reason, step  # type: ignore[return-value]
        outcome = "ok"
        try:
            target = (
                page.locator(f'[data-ui-eval-id="{int(action["id"])}"]').first
                if "id" in action
                else None
            )
            if kind == "click" and target is not None:
                target.click(timeout=5000)
            elif kind == "type" and target is not None:
                target.fill(str(action.get("text", "")), timeout=5000)
                if action.get("submit"):
                    target.press("Enter")
            elif kind == "select" and target is not None:
                target.select_option(label=str(action.get("option", "")), timeout=5000)
            elif kind == "scroll":
                delta = -600 if action.get("direction") == "up" else 600
                page.mouse.wheel(0, delta)
            elif kind == "back":
                page.go_back(timeout=10000)
            elif kind == "wait":
                page.wait_for_timeout(2000)
            else:
                outcome = "unknown action or missing id"
            page.wait_for_timeout(700)
        except Exception as exc:
            outcome = f"failed: {str(exc).splitlines()[0][:200]}"
        history.append(f"{step}: {json.dumps(action, ensure_ascii=False)[:300]} -> {outcome}")
    raise RuntimeError("Step budget exhausted without a valid answer")


def evaluate_app(
    task: UiTask,
    app: Path,
    config: UiEvalConfig,
    output: Path,
    case_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Start one application and evaluate all of its test cases in fresh browser contexts."""
    from playwright.sync_api import sync_playwright

    output.mkdir(parents=True)
    agent = UiAgent(config)
    started = time.monotonic()
    results: list[CaseResult] = []
    selected = list(enumerate(task.ui_instruct))
    if case_indices is not None:
        selected = [(index, task.ui_instruct[index]) for index in case_indices]
    record: dict[str, Any] = {"webgen_id": task.id, "application": str(app)}
    phase = "launch"
    with tempfile.TemporaryDirectory(prefix=f"ui-eval-{task.id}-") as tmp:
        try:
            with _launch_with_retry(app, config, Path(tmp)) as (url, kind):
                record["launch_kind"] = kind
                phase = "evaluation"
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(channel=config.browser_channel)
                    try:
                        for index, case in selected:
                            trace: list[Any] = []
                            context = browser.new_context(
                                viewport={
                                    "width": config.viewport_width,
                                    "height": config.viewport_height,
                                }
                            )
                            page = context.new_page()
                            page.on("dialog", lambda dialog: dialog.accept())
                            try:
                                verdict, reason, steps = run_case(
                                    page, agent, url, case, config, trace
                                )
                                error = None
                            except Exception as exc:
                                verdict, reason, steps, error = None, "", 0, str(exc)[:500]
                            with suppress(Exception):
                                page.screenshot(path=str(output / f"case-{index:02d}.png"))
                            context.close()
                            results.append(
                                CaseResult(
                                    index=index,
                                    task=case.task,
                                    expected_result=case.expected_result,
                                    verdict=verdict,
                                    reason=reason,
                                    steps=steps,
                                    error=error,
                                )
                            )
                            (output / f"case-{index:02d}-trace.json").write_text(
                                json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
                            )
                    finally:
                        browser.close()
            record["status"] = (
                "completed" if all(r.error is None for r in results) else "case_errors"
            )
        except Exception as exc:
            record["status"] = "launch_failed" if phase == "launch" else "evaluation_failed"
            record["error"] = str(exc)[:2000]
        for log in sorted(Path(tmp).glob("attempt-*/server.log")):
            shutil.copy(log, output / f"{log.parent.name}-server.log")
    # Infrastructure failures are missing observations, not negative verdicts.
    if len(results) < len(selected):
        results += [
            CaseResult(
                index=index,
                task=case.task,
                expected_result=case.expected_result,
                verdict=None,
                reason="case was not evaluated",
                steps=0,
                error=record.get("error"),
            )
            for index, case in selected[len(results) :]
        ]
    counts = {name: sum(r.verdict == name for r in results) for name in SCORES}
    record.update(
        {
            "cases": [r.model_dump() for r in results],
            "counts": counts,
            "accuracy": (
                sum(SCORES[r.verdict] for r in results if r.verdict is not None)
                / sum(r.verdict is not None for r in results)
                if any(r.verdict is not None for r in results)
                else None
            ),
            "evaluated_cases": sum(r.verdict is not None for r in results),
            "unevaluated_cases": sum(r.verdict is None for r in results),
            "usage": agent.usage.model_dump(),
            "seconds": time.monotonic() - started,
        }
    )
    (output / "app-result.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return record


# --------------------------------------------------------------------------- batch


def load_tasks(path: Path, identifiers: list[str]) -> list[UiTask]:
    rows = {
        row.id: row
        for row in (
            UiTask.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    missing = [identifier for identifier in identifiers if identifier not in rows]
    if missing:
        raise ValueError(f"Unknown WebGen IDs: {missing}")
    return [rows[identifier] for identifier in identifiers]


def run(
    config_path: Path,
    test_jsonl: Path,
    apps: dict[str, Path],
    variant: str,
    output: Path,
    tracking: TrackingSettings,
    *,
    case_indices: list[int] | None = None,
) -> str:
    """Evaluate one variant (a mapping WebGen ID -> application directory)."""
    config = UiEvalConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    tasks = load_tasks(test_jsonl, sorted(apps))
    if case_indices is not None and (
        len(tasks) != 1
        or not case_indices
        or len(set(case_indices)) != len(case_indices)
        or any(i < 0 or i >= len(tasks[0].ui_instruct) for i in case_indices)
    ):
        raise ValueError("Case indices must be unique valid indices for exactly one task")
    for identifier, path in apps.items():
        if not path.is_dir():
            raise ValueError(f"Application for {identifier} does not exist: {path}")
    commit, branch = committed_version(allow_untracked_under=(Path("results"),))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    mlflow.set_tracking_uri(tracking.mlflow_tracking_uri)
    mlflow.set_experiment(tracking.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{branch}-webgen-ui-eval-{variant}") as active:
        run_id = str(active.info.run_id)
        mlflow.set_tags(
            {
                "stage": "evaluation",
                "dataset": config.dataset,
                "model_family": "qwen-ui-agent",
                "pr": config.pr,
                "commit": commit,
                "variant": variant,
                "mlflow.note.content": (
                    "Independent WebGen-style UI evaluation: a browser agent executes each "
                    "ui_instruct case and returns YES/PARTIAL/NO; accuracy counts PARTIAL as 0.5."
                ),
            }
        )
        mlflow.log_params(
            {
                "commit": commit,
                "seed": tracking.seed,
                "variant": variant,
                "task_count": len(tasks),
                "model": config.model,
                "max_steps": config.max_steps,
            }
        )
        mlflow.log_text(config_path.read_text(encoding="utf-8"), "inputs/config.yaml")
        mlflow.log_dict({k: str(v) for k, v in apps.items()}, "inputs/apps.json")
        mlflow.log_dict({"case_indices": case_indices}, "inputs/case-selection.json")
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=config.parallel_apps) as pool:
            records = list(
                pool.map(
                    lambda task: evaluate_app(
                        task,
                        apps[task.id].resolve(),
                        config,
                        output / f"task-{task.id}",
                        case_indices,
                    ),
                    tasks,
                )
            )
        cases = [case for record in records for case in record["cases"]]
        totals = TokenUsage()
        for record in records:
            for name in ("requests", "retries", "input_tokens", "output_tokens", "total_tokens"):
                setattr(totals, name, getattr(totals, name) + record["usage"][name])
        summary = {
            "run_id": run_id,
            "commit": commit,
            "variant": variant,
            "config_path": str(config_path),
            "seed": tracking.seed,
            "case_count": len(cases),
            "yes": sum(c["verdict"] == "YES" for c in cases),
            "partial": sum(c["verdict"] == "PARTIAL" for c in cases),
            "no": sum(c["verdict"] == "NO" for c in cases),
            "accuracy": (
                sum(SCORES[c["verdict"]] for c in cases if c["verdict"] is not None)
                / sum(c["verdict"] is not None for c in cases)
                if any(c["verdict"] is not None for c in cases)
                else None
            ),
            "evaluated_cases": sum(c["verdict"] is not None for c in cases),
            "unevaluated_cases": sum(c["verdict"] is None for c in cases),
            "launch_failures": [r["webgen_id"] for r in records if r["status"] == "launch_failed"],
            "case_errors": [r["webgen_id"] for r in records if r["status"] == "case_errors"],
            "evaluation_failures": [
                r["webgen_id"] for r in records if r["status"] == "evaluation_failed"
            ],
            "per_task": {
                r["webgen_id"]: {"accuracy": r["accuracy"], "counts": r["counts"]} for r in records
            },
            "eval_tokens": totals.total_tokens,
        }
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        mlflow.log_dict(summary, "outputs/summary.json")
        mlflow.log_metrics(
            {
                "yes": float(summary["yes"]),
                "partial": float(summary["partial"]),
                "no": float(summary["no"]),
                "case_count": float(len(cases)),
                "launch_failures": float(len(summary["launch_failures"])),
                "case_errors": float(len(summary["case_errors"])),
                "evaluation_failures": float(len(summary["evaluation_failures"])),
                "eval_tokens": float(totals.total_tokens),
                "eval_seconds": time.monotonic() - started,
            }
        )
        if summary["accuracy"] is not None:
            mlflow.log_metric("accuracy", summary["accuracy"])
        for record in records:
            if record["accuracy"] is not None:
                mlflow.log_metric(f"accuracy_{record['webgen_id']}", record["accuracy"])
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/webgen-ui-eval.yaml"))
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument(
        "--apps", type=Path, required=True, help="JSON mapping WebGen ID -> app directory"
    )
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-index", type=int, action="append")
    args = parser.parse_args()
    apps = {
        key: Path(value) for key, value in json.loads(args.apps.read_text(encoding="utf-8")).items()
    }
    run_id = run(
        args.config,
        args.test_jsonl,
        apps,
        args.variant,
        args.output,
        TrackingSettings(),
        case_indices=args.case_index,
    )
    print(run_id)


if __name__ == "__main__":
    main()
