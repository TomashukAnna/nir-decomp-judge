"""Offline tests for the LLM-only select-and-adapt selector."""

import json
from pathlib import Path

import pytest

from decomp_judge.llm_requirement_selector import (
    LlmRequirementSelectionConfig,
    extract_json,
    select_and_adapt,
)
from decomp_judge.selected_repair_pipeline import load_selector_config


def _card(identifier: str) -> dict[str, object]:
    return {
        "id": identifier,
        "criterion": f"Criterion for {identifier}.",
        "selector_text": "Text.",
        "applies_when": "Always.",
        "source_ids": [f"webgen-train-000001-{identifier}"],
        "rule": "llm",
        "parameters": {},
        "instructions": "Inspect the code.",
        "checker_status": "not_applicable",
    }


def _config(tmp_path: Path, *, minimum: int = 1, maximum: int = 2) -> LlmRequirementSelectionConfig:
    bank = tmp_path / "bank.json"
    bank.write_text(json.dumps([_card("ui.color"), _card("account.own_data")]), encoding="utf-8")
    prompt = tmp_path / "prompt.md"
    prompt.write_text(
        "SPEC {{SPECIFICATION}}\nBANK {{BANK}}\n{{MIN_REQUIREMENTS}}-{{MAX_REQUIREMENTS}}",
        encoding="utf-8",
    )
    return LlmRequirementSelectionConfig(
        method="llm_adapt",
        bank=bank,
        prompt=prompt,
        api_base="http://unused",
        model="fake",
        cache=tmp_path / "cache.json",
        min_requirements=minimum,
        max_requirements=maximum,
    )


class ScriptedChat:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.replies[len(self.prompts) - 1]

    def statistics(self) -> dict[str, int]:
        return {"requests": len(self.prompts), "total_tokens": 100 * len(self.prompts)}


def _reply(*identifiers: str) -> str:
    return json.dumps(
        {
            "requirements": [
                {
                    "requirement_id": identifier,
                    "adapted_criterion": f"Concrete {identifier}\nfor teal.",
                    "parameters": {"color": "teal"},
                    "explicit_in_spec": identifier == "ui.color",
                    "implicit_reason": "" if identifier == "ui.color" else "accounts",
                }
                for identifier in identifiers
            ]
        }
    )


def test_adapted_wording_reaches_judge_under_original_id(tmp_path: Path) -> None:
    chat = ScriptedChat(
        ["<think>x</think>```json\n" + _reply("ui.color", "account.own_data") + "```"]
    )
    selection = select_and_adapt("Use teal.", _config(tmp_path), chat_client=chat)

    assert "SPEC Use teal." in chat.prompts[0]
    assert '"id": "ui.color"' in chat.prompts[0]
    assert selection.judge_requirements() == [
        {"requirement_id": "ui.color", "criteria": "Concrete ui.color for teal."},
        {"requirement_id": "account.own_data", "criteria": "Concrete account.own_data for teal."},
    ]
    assert selection.requirements[0].original_criterion == "Criterion for ui.color."
    assert selection.implicit_count() == 1
    assert selection.usage.totals().total_tokens == 100


def test_unknown_id_triggers_one_format_repair(tmp_path: Path) -> None:
    chat = ScriptedChat([_reply("made.up"), _reply("ui.color")])
    selection = select_and_adapt("Use teal.", _config(tmp_path), chat_client=chat)

    assert selection.format_repairs == 1
    assert "made.up" in chat.prompts[1]
    assert [item.requirement_id for item in selection.requirements] == ["ui.color"]


def test_rejects_after_bounded_repairs(tmp_path: Path) -> None:
    chat = ScriptedChat([_reply("ui.color", "ui.color")] * 3)
    with pytest.raises(ValueError, match="duplicated"):
        select_and_adapt("Use teal.", _config(tmp_path), chat_client=chat)
    assert len(chat.prompts) == 3


def test_count_bounds_are_enforced(tmp_path: Path) -> None:
    chat = ScriptedChat([_reply("ui.color")] * 3)
    with pytest.raises(ValueError, match="between 2 and 2"):
        select_and_adapt("Use teal.", _config(tmp_path, minimum=2), chat_client=chat)


def test_extract_json_rejects_text_without_object() -> None:
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_pipeline_dispatches_on_method(tmp_path: Path) -> None:
    llm = tmp_path / "llm.yaml"
    llm.write_text(
        "method: llm_adapt\nbank: b.json\nprompt: p.md\napi_base: x\nmodel: m\n"
        "cache: c.json\nmin_requirements: 1\nmax_requirements: 3\n",
        encoding="utf-8",
    )
    assert isinstance(load_selector_config(llm), LlmRequirementSelectionConfig)
    assert not isinstance(
        load_selector_config(Path("configs/requirement-selection.yaml")),
        LlmRequirementSelectionConfig,
    )


def test_visual_card_limit_is_enforced(tmp_path: Path) -> None:
    config = _config(tmp_path).model_copy(
        update={"visual_requirement_ids": ["ui.color"], "max_visual_requirements": 0}
    )
    chat = ScriptedChat([_reply("ui.color")] * 3)
    with pytest.raises(ValueError, match="visual cards"):
        select_and_adapt("Use teal.", config, chat_client=chat)


def test_hints_and_always_cards_extend_the_checklist(tmp_path: Path) -> None:
    config = _config(tmp_path, maximum=1).model_copy(
        update={"max_hints": 2, "always_requirements": ["account.own_data"]}
    )
    reply = json.loads(_reply("ui.color"))
    # Unknown, repeated and already selected IDs are dropped because hints are optional.
    reply["hints"] = ["missing.card", "ui.color", "account.own_data"]
    selection = select_and_adapt("Spec", config, chat_client=ScriptedChat([json.dumps(reply)]))
    assert [item.requirement_id for item in selection.requirements] == [
        "ui.color",
        "account.own_data",
    ]
    assert selection.hints == []
    config = config.model_copy(update={"always_requirements": [], "cache": tmp_path / "c2.json"})
    selection = select_and_adapt("Spec", config, chat_client=ScriptedChat([json.dumps(reply)]))
    assert [hint.requirement_id for hint in selection.hints] == ["account.own_data"]
