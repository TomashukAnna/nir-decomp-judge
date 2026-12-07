"""Tests for deterministic compilation of selected bank cards."""

from typing import Literal

import pytest

from decomp_judge.requirement_compiler import compile_requirements
from decomp_judge.requirement_selector import SelectedTemplate
from decomp_judge.requirement_templates import Template


def template(identifier: str, rule: Literal["code", "llm"]) -> Template:
    return Template(
        id=identifier,
        criterion="Общее требование.",
        selector_text="A general reusable requirement.",
        applies_when="Always for this test.",
        source_ids=["webgen-train-000001-R1"],
        rule=rule,
        parameters={},
        instructions="Inspect the application.",
        checker_status="not_applicable" if rule == "llm" else "planned",
    )


def test_compiler_preserves_general_criterion_and_route() -> None:
    compiled = compile_requirements(
        "A specification.",
        [template("collection.search", "llm"), template("ui.background_color", "code")],
        [
            SelectedTemplate("collection.search", rule_matched=True, similarity=0.8),
            SelectedTemplate("ui.background_color", rule_matched=False, similarity=0.4),
        ],
    )
    assert [(item.requirement_id, item.route) for item in compiled] == [
        ("collection.search", "llm"),
        ("ui.background_color", "code"),
    ]
    assert compiled[0].criteria == "A general reusable requirement."


def test_compiler_rejects_empty_selection() -> None:
    with pytest.raises(ValueError, match="no requirement"):
        compile_requirements("A specification.", [template("collection.search", "llm")], [])
