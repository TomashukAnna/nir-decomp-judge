"""Offline tests for the WebGen-style UI evaluation helpers."""

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

import pytest

import decomp_judge.webgen_ui_eval as evaluator
from decomp_judge.selector_usage import TokenUsage
from decomp_judge.webgen_ui_eval import (
    UiEvalConfig,
    _parse_action,
    launch_command,
    load_tasks,
    running_app,
)


def _config(tmp_path: Path) -> UiEvalConfig:
    return UiEvalConfig(
        api_base="http://unused",
        model="fake",
        node_bin=tmp_path / "node" / "bin" / "node",
        app_python=tmp_path / "venv" / "bin" / "python",
        dataset="test",
        pr="none",
    )


def test_parse_action_ignores_think_block_and_fences() -> None:
    reply = '<think>{"action":"click"}</think>```json\n{"action": "answer", "verdict": "YES"}\n```'
    assert _parse_action(reply) == {"action": "answer", "verdict": "YES"}


def test_parse_action_requires_action() -> None:
    with pytest.raises(ValueError):
        _parse_action('{"thought": "x"}')


def test_static_app_is_served_from_index_directory(tmp_path: Path) -> None:
    app = tmp_path / "app"
    (app / "public").mkdir(parents=True)
    (app / "public" / "index.html").write_text("<h1>x</h1>", encoding="utf-8")
    command, kind = launch_command(app, _config(tmp_path), 1234)
    assert kind == "static"
    assert command[-1] == str(app / "public")
    assert "1234" in command


def test_node_app_without_dependencies_runs_main(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "package.json").write_text(json.dumps({"main": "server.js"}), encoding="utf-8")
    command, kind = launch_command(app, _config(tmp_path), 1234)
    assert kind == "node"
    assert command[-1] == "server.js"


def test_dependency_install_does_not_inherit_llm_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "package.json").write_text(json.dumps({"dependencies": {"express": "1"}}))
    monkeypatch.setenv("LITELLM_API_KEY", "test-key")
    captured: dict[str, object] = {}

    def fake_run(*args: object, **kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr("decomp_judge.webgen_ui_eval.subprocess.run", fake_run)
    launch_command(app, _config(tmp_path), 1234)
    assert isinstance(captured["env"], dict)
    assert "LITELLM_API_KEY" not in captured["env"]


def test_node_server_without_package_json_is_not_served_statically(tmp_path: Path) -> None:
    app = tmp_path / "app"
    (app / "public").mkdir(parents=True)
    (app / "public" / "index.html").write_text("<h1>x</h1>", encoding="utf-8")
    (app / "server.js").write_text("http.createServer((q, s) => {});", encoding="utf-8")
    command, kind = launch_command(app, _config(tmp_path), 1234)
    assert kind == "node"
    assert command[-1] == "server.js"


def test_client_script_next_to_index_stays_static(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "index.html").write_text("<script src='app.js'></script>", encoding="utf-8")
    (app / "app.js").write_text("document.title = 'x';", encoding="utf-8")
    assert launch_command(app, _config(tmp_path), 1234)[1] == "static"


def test_load_tasks_reads_ui_cases(tmp_path: Path) -> None:
    source = tmp_path / "test.jsonl"
    source.write_text(
        json.dumps(
            {
                "id": "000001",
                "instruction": "Build it.",
                "ui_instruct": [{"task": "Open", "expected_result": "Opens", "extra": 1}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    task = load_tasks(source, ["000001"])[0]
    assert task.ui_instruct[0].expected_result == "Opens"
    with pytest.raises(ValueError):
        load_tasks(source, ["000002"])


def test_static_server_starts_and_stops(tmp_path: Path) -> None:
    app = tmp_path / "source"
    app.mkdir()
    (app / "index.html").write_text("hello", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    config = _config(tmp_path).model_copy(update={"app_python": Path(sys.executable)})
    with running_app(app, config, work) as (url, kind):
        assert kind == "static"
        with urlopen(url, timeout=5) as response:
            assert response.read() == b"hello"
    with pytest.raises(OSError):
        urlopen(url, timeout=2)


def test_python_app_uses_separate_environment(tmp_path: Path) -> None:
    app = tmp_path / "source"
    app.mkdir()
    (app / "app.py").write_text(
        "import http.server, os\n"
        "http.server.HTTPServer(('127.0.0.1', int(os.environ['PORT'])), "
        "http.server.SimpleHTTPRequestHandler).serve_forever()\n",
        encoding="utf-8",
    )
    work = tmp_path / "work"
    work.mkdir()
    config = _config(tmp_path).model_copy(update={"app_python": Path(sys.executable)})
    with running_app(app, config, work) as (url, kind):
        assert kind == "python"
        assert (work / "python-env" / "pyvenv.cfg").is_file()
        with urlopen(url, timeout=5) as response:
            assert response.status == 200


def test_launch_failure_is_not_a_negative_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeAgent:
        def __init__(self, config: UiEvalConfig) -> None:
            self.usage = TokenUsage()

    @contextmanager
    def failed_launch(*args: object, **kwargs: object) -> Iterator[tuple[str, str]]:
        raise RuntimeError("server unavailable")
        yield

    monkeypatch.setattr(evaluator, "UiAgent", FakeAgent)
    monkeypatch.setattr(evaluator, "_launch_with_retry", failed_launch)
    task = evaluator.UiTask.model_validate(
        {
            "id": "000001",
            "instruction": "Test",
            "ui_instruct": [{"task": "Open", "expected_result": "Visible"}],
        }
    )
    result = evaluator.evaluate_app(task, tmp_path, _config(tmp_path), tmp_path / "out")
    assert result["cases"][0]["verdict"] is None
    assert result["counts"]["NO"] == 0
    assert result["accuracy"] is None
    assert result["unevaluated_cases"] == 1


def test_retry_selects_original_case_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import playwright.sync_api

    class FakeAgent:
        def __init__(self, config: UiEvalConfig) -> None:
            self.usage = TokenUsage()

    class Page:
        def on(self, *args: object) -> None:
            pass

        def screenshot(self, **kwargs: object) -> None:
            pass

    class Context:
        def new_page(self) -> Page:
            return Page()

        def close(self) -> None:
            pass

    class Browser:
        def new_context(self, **kwargs: object) -> Context:
            return Context()

        def close(self) -> None:
            pass

    class BrowserType:
        def launch(self, **kwargs: object) -> Browser:
            return Browser()

    class Playwright:
        chromium = BrowserType()

        def __enter__(self) -> "Playwright":
            return self

        def __exit__(self, *args: object) -> None:
            pass

    @contextmanager
    def launch(*args: object, **kwargs: object) -> Iterator[tuple[str, str]]:
        yield "http://localhost", "static"

    seen: list[str] = []

    def case(*args: object) -> tuple[str, str, int]:
        item = args[3]
        assert isinstance(item, evaluator.UiCase)
        seen.append(item.task)
        return "YES", "observed", 1

    monkeypatch.setattr(evaluator, "UiAgent", FakeAgent)
    monkeypatch.setattr(evaluator, "_launch_with_retry", launch)
    monkeypatch.setattr(evaluator, "run_case", case)
    monkeypatch.setattr(playwright.sync_api, "sync_playwright", Playwright)
    task = evaluator.UiTask.model_validate(
        {
            "id": "000001",
            "instruction": "Test",
            "ui_instruct": [
                {"task": "first", "expected_result": "one"},
                {"task": "second", "expected_result": "two"},
            ],
        }
    )
    result = evaluator.evaluate_app(task, tmp_path, _config(tmp_path), tmp_path / "out", [1])
    assert seen == ["second"]
    assert result["cases"][0]["index"] == 1
    assert result["evaluated_cases"] == 1
