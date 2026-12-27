"""Offline tests for the WebGen-style UI evaluation helpers."""

import json
from pathlib import Path

import pytest

from decomp_judge.webgen_ui_eval import UiEvalConfig, _parse_action, launch_command, load_tasks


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
