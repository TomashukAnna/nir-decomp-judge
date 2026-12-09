"""Tests for the rule-first and TF-IDF requirement selector."""

import json
from pathlib import Path

import pytest

from decomp_judge.requirement_selector import RequirementSelector, build_selector


def selector() -> RequirementSelector:
    root = Path(__file__).resolve().parents[1]
    return build_selector(
        root / "configs/requirement-bank.json",
        min_similarity=1.0,
    )


def test_high_precision_rule_selects_booking() -> None:
    selected = selector().select("Users can reserve rooms and choose a date.")
    assert {item.template_id for item in selected} == {"booking.create"}
    assert selected[0].rule_matched


def test_rule_does_not_confuse_seo_with_collection_search() -> None:
    selected = selector().select("Update the SEO title after a URL query parameter changes.")
    assert "collection.search" not in {item.template_id for item in selected}


def test_rules_select_explicit_user_actions() -> None:
    selected = selector().select(
        "Users can upload travel documents, pay for reservations, and download confirmations."
    )
    assert {item.template_id for item in selected} == {
        "file.download",
        "file.upload",
        "payment.pay",
    }


def test_guardrail_rules_select_deep_requirements() -> None:
    selected = selector().select(
        "Users upload answer sheets and the system generates a score report from them."
    )
    assert "result.input_traceability" in {item.template_id for item in selected}
    selected = selector().select("Users can add, edit, and delete records in the database.")
    assert "data.persistence" in {item.template_id for item in selected}


def test_guardrail_rules_need_both_signals() -> None:
    selected = selector().select("Users can upload a profile picture.")
    assert "result.input_traceability" not in {item.template_id for item in selected}


def test_vector_search_matches_a_bank_description() -> None:
    selected = build_selector(
        Path(__file__).resolve().parents[1] / "configs/requirement-bank.json",
        min_similarity=0.1,
        top_k=1,
    ).select("The application restores the latest form values after the user reloads the page.")
    assert [item.template_id for item in selected] == ["form.state_restore"]
    assert not selected[0].rule_matched


def test_blank_query_is_rejected() -> None:
    with pytest.raises(ValueError, match="must not be blank"):
        selector().select("  ")


def test_invalid_vector_settings_are_rejected() -> None:
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError, match="min_similarity"):
        build_selector(
            root / "configs/requirement-bank.json",
            min_similarity=1.1,
        )
    with pytest.raises(ValueError, match="top_k"):
        build_selector(
            root / "configs/requirement-bank.json",
            top_k=0,
        )


def test_bank_contains_selector_patterns() -> None:
    root = Path(__file__).resolve().parents[1]
    bank = json.loads((root / "configs/requirement-bank.json").read_text("utf-8"))
    assert any(card.get("selector_patterns") for card in bank)
