"""Tests for functional taxonomy validation and lookup."""

from pathlib import Path

import pytest

from decomp_judge.functional_taxonomy import (
    FunctionalTaxonomy,
    load_taxonomy,
    templates_for_facets,
)


def test_taxonomy_covers_the_current_bank() -> None:
    root = Path(__file__).resolve().parents[1]
    taxonomy = load_taxonomy(
        root / "configs/requirement-functional-taxonomy.json",
        root / "configs/requirement-bank.json",
    )
    assert len(taxonomy.facets) == 12
    assert len(taxonomy.template_facets) == 55


def test_facets_are_overlapping_functional_capabilities() -> None:
    root = Path(__file__).resolve().parents[1]
    taxonomy = load_taxonomy(
        root / "configs/requirement-functional-taxonomy.json",
        root / "configs/requirement-bank.json",
    )
    selected = templates_for_facets(taxonomy, {"transactions_booking", "planning_progress"})
    assert {"payment.pay", "booking.create", "schedule.create"} <= selected


def test_unknown_facet_is_rejected() -> None:
    taxonomy = FunctionalTaxonomy.model_validate(
        {
            "version": "test",
            "facets": [{"id": "known", "title": "Known", "description": "Known facet"}],
            "template_facets": {"test.card": ["known"]},
        }
    )
    with pytest.raises(ValueError, match="Unknown facet"):
        templates_for_facets(taxonomy, {"missing"})
