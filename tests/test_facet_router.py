"""Tests for the soft functional router without external embedding calls."""

from decomp_judge.facet_router import FacetRouter
from decomp_judge.functional_taxonomy import FunctionalTaxonomy


class FakeClient:
    def embed(self, texts: list[str]) -> list[list[float]]:
        assert texts == ["Users can pay for a reservation."]
        return [[1.0, 0.0]]


def taxonomy() -> FunctionalTaxonomy:
    return FunctionalTaxonomy.model_validate(
        {
            "version": "test",
            "facets": [
                {"id": "transactions", "title": "Transactions", "description": "Payments"},
                {"id": "analytics", "title": "Analytics", "description": "Reports"},
            ],
            "template_facets": {"payment.pay": ["transactions"]},
        }
    )


def test_router_returns_only_best_matching_facets() -> None:
    routed = FacetRouter(taxonomy(), [[1.0, 0.0], [0.0, 1.0]], min_similarity=0.8, top_k=1).route(
        "Users can pay for a reservation.", FakeClient()
    )
    assert [(item.facet_id, item.similarity) for item in routed] == [("transactions", 1.0)]
