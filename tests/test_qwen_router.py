"""Tests for constrained Qwen facet parsing."""

import pytest

from decomp_judge.functional_taxonomy import FunctionalTaxonomy
from decomp_judge.qwen_router import QwenFacetRouter


class FakeClient:
    def __init__(self, response: str) -> None:
        self.response = response

    def complete(self, prompt: str) -> str:
        assert "SPECIFICATION=" in prompt
        return self.response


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
