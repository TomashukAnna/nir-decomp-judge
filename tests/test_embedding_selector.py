"""Tests for the embedding selector without calling an external endpoint."""

import json
from pathlib import Path

import pytest

from decomp_judge.embedding_selector import (
    EmbeddingConfig,
    EmbeddingRequirementSelector,
    bank_fingerprint,
    cosine_scores,
    load_or_create_selector,
)
from decomp_judge.requirement_templates import Template


class FakeClient:
    """Deterministic embedding client for unit tests."""

    def __init__(self, responses: list[list[list[float]]]) -> None:
        self._responses = responses
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return self._responses.pop(0)


def card(identifier: str, text: str, patterns: list[str] | None = None) -> Template:
    return Template(
        id=identifier,
        criterion="criterion",
        selector_text=text,
        selector_patterns=patterns or [],
        applies_when="when relevant",
        source_ids=["webgen-train-001-001"],
        rule="llm",
        parameters={},
        instructions="inspect the application",
    )


def test_semantic_selection_combines_rules_and_embeddings() -> None:
    selector = EmbeddingRequirementSelector(
        [
            card("search.catalog", "find catalog", [r"\bsearch\b"]),
            card("team.roster", "manage teams"),
        ],
        [[1.0, 0.0], [0.0, 1.0]],
        min_similarity=0.8,
        top_k=1,
    )
    client = FakeClient([[[1.0, 0.0]]])
    selected = selector.select("Users search a catalogue.", client)
    assert [item.template_id for item in selected] == ["search.catalog"]
    assert selected[0].rule_matched


def test_incompatible_embedding_dimensions_are_rejected() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        cosine_scores([1.0], [[1.0, 0.0]])


def test_cache_is_reused_only_for_the_same_model_and_bank(tmp_path: Path) -> None:
    bank = tmp_path / "bank.json"
    bank.write_text(
        json.dumps([card("search.catalog", "find catalog").model_dump()]), encoding="utf-8"
    )
    config = EmbeddingConfig(
        bank=bank,
        api_base="https://example.invalid/v1",
        model="model-a",
        cache=tmp_path / "cache.json",
        min_similarity=0.5,
        top_k=1,
    )
    first = FakeClient([[[1.0, 0.0]]])
    load_or_create_selector(config, first)
    assert first.calls == [["find catalog"]]
    second = FakeClient([])
    load_or_create_selector(config, second)
    assert second.calls == []


def test_fingerprint_changes_when_selector_text_changes() -> None:
    assert bank_fingerprint([card("search.catalog", "find catalog")]) != bank_fingerprint(
        [card("search.catalog", "find another catalog")]
    )


def test_boost_changes_semantic_rank_without_excluding_cards() -> None:
    selector = EmbeddingRequirementSelector(
        [card("search.catalog", "search"), card("team.roster", "team")],
        [[1.0, 0.0], [0.9, 0.1]],
        min_similarity=0.0,
        top_k=1,
    )
    selected = selector.select(
        "query",
        FakeClient([[[1.0, 0.0]]]),
        score_boosts={"team.roster": 0.2},
    )
    assert [item.template_id for item in selected] == ["team.roster"]
