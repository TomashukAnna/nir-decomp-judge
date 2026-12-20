"""Offline tests for the reusable Qwen + facet + E5 selection component."""

import json
from pathlib import Path

from decomp_judge.requirement_bank_selector import (
    RequirementSelectionConfig,
    select_requirements,
)


class FakeEmbeddingClient:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        if len(texts) == 2:
            return [[1.0, 0.0], [0.0, 1.0]]
        return [[1.0, 0.0]]

    def statistics(self) -> dict[str, int]:
        return {
            "requests": 2,
            "cache_hits": 3,
            "cache_misses": 1,
            "input_tokens": 11,
            "total_tokens": 11,
            "usage_events": 2,
        }


class FakeChatClient:
    def complete(self, _prompt: str) -> str:
        return '{"facet_ids":["forms"]}'

    def statistics(self) -> dict[str, int]:
        return {
            "requests": 1,
            "input_tokens": 7,
            "output_tokens": 3,
            "total_tokens": 10,
            "usage_events": 1,
        }


def test_selects_traceable_judge_requirements_from_bank_only(tmp_path: Path) -> None:
    bank = tmp_path / "bank.json"
    bank.write_text(
        json.dumps(
            [
                {
                    "id": "form.submit",
                    "criterion": "A user can submit the form.",
                    "selector_text": "Users can submit a form.",
                    "applies_when": "The specification has a form.",
                    "source_ids": ["webgen-train-000001-R1"],
                    "rule": "llm",
                    "parameters": {},
                    "instructions": "Inspect the form.",
                    "checker_status": "not_applicable",
                },
                {
                    "id": "search.catalog",
                    "criterion": "A user can search the catalogue.",
                    "selector_text": "Users can search a catalogue.",
                    "applies_when": "The specification has search.",
                    "source_ids": ["webgen-train-000002-R1"],
                    "rule": "llm",
                    "parameters": {},
                    "instructions": "Inspect search.",
                    "checker_status": "not_applicable",
                },
            ]
        ),
        encoding="utf-8",
    )
    taxonomy = tmp_path / "taxonomy.json"
    taxonomy.write_text(
        json.dumps(
            {
                "version": "test",
                "facets": [{"id": "forms", "title": "Forms", "description": "Forms"}],
                "template_facets": {
                    "form.submit": ["forms"],
                    "search.catalog": ["forms"],
                },
            }
        ),
        encoding="utf-8",
    )
    selection = select_requirements(
        "Users submit a survey.",
        RequirementSelectionConfig(
            bank=bank,
            taxonomy=taxonomy,
            api_base="https://example.invalid/v1",
            embedding_model="e5",
            qwen_model="qwen",
            embedding_cache=tmp_path / "embeddings.json",
            qwen_cache=tmp_path / "router.json",
            min_similarity=0.8,
            top_k=1,
            facet_boost=0.0,
        ),
        embedding_client=FakeEmbeddingClient(),
        chat_client=FakeChatClient(),
    )
    assert selection.selected_facets == ["forms"]
    assert [item.requirement_id for item in selection.requirements] == ["form.submit"]
    assert selection.judge_requirements() == [
        {"requirement_id": "form.submit", "criteria": "A user can submit the form."}
    ]
    assert selection.usage.embedding.total_tokens == 11
    assert selection.usage.router.total_tokens == 10
    assert selection.usage.totals().total_tokens == 21
    artifact = selection.usage.as_artifact()
    assert isinstance(artifact["totals"], dict)
    assert artifact["totals"]["cache_hits"] == 3
