"""Tests for constrained Qwen facet parsing."""

from pathlib import Path

import pytest

from decomp_judge.functional_taxonomy import FunctionalTaxonomy
from decomp_judge.qwen_router import CachedChatClient, QwenFacetRouter


class FakeClient:
    def __init__(self, response: str) -> None:
        self.response = response

    def complete(self, prompt: str) -> str:
        assert "SPECIFICATION=" in prompt
        return self.response


class CountingClient:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        return '{"facet_ids":["forms"]}'


def taxonomy() -> FunctionalTaxonomy:
    return FunctionalTaxonomy.model_validate(
        {
            "version": "x",
            "facets": [{"id": "forms", "title": "Forms", "description": "Forms"}],
            "template_facets": {"form.submit": ["forms"]},
        }
    )


def test_qwen_router_accepts_known_json_labels() -> None:
    routed = QwenFacetRouter(taxonomy()).route(
        "Fill a survey.", FakeClient('{"facet_ids":["forms"]}')
    )
    assert [item.facet_id for item in routed] == ["forms"]


def test_qwen_router_rejects_unknown_labels() -> None:
    with pytest.raises(ValueError, match="unknown"):
        QwenFacetRouter(taxonomy()).route("x", FakeClient('{"facet_ids":["made_up"]}'))


def test_cached_client_reuses_successful_router_response(tmp_path: Path) -> None:
    source = CountingClient()
    cached = CachedChatClient(
        source,
        model="qwen",
        api_base="https://example.invalid/v1",
        path=tmp_path / "qwen.json",
    )
    assert cached.complete("one prompt") == '{"facet_ids":["forms"]}'
    assert cached.complete("one prompt") == '{"facet_ids":["forms"]}'
    assert source.calls == 1
    assert cached.statistics()["cache_hits"] == 1
