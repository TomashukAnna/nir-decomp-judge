"""Softly combine global embedding selection with functional facet routing."""

from decomp_judge.embedding_selector import EmbeddingClient, EmbeddingRequirementSelector
from decomp_judge.facet_router import FacetRouter, RoutedFacet
from decomp_judge.functional_taxonomy import FunctionalTaxonomy, templates_for_facets
from decomp_judge.requirement_selector import SelectedTemplate


class FacetedRequirementSelector:
    """Boost relevant cards but retain all global candidates and exact rules."""

    def __init__(
        self,
        selector: EmbeddingRequirementSelector,
        router: FacetRouter,
        taxonomy: FunctionalTaxonomy,
        *,
        facet_boost: float,
    ) -> None:
        if facet_boost < 0:
            raise ValueError("facet_boost must not be negative")
        self._selector = selector
        self._router = router
        self._taxonomy = taxonomy
        self._facet_boost = facet_boost

    def select(
        self, specification: str, client: EmbeddingClient
    ) -> tuple[list[SelectedTemplate], list[RoutedFacet]]:
        """Embed one specification once, then route and softly re-rank cards."""
        response = client.embed([specification])
        if len(response) != 1:
            raise ValueError("Provider must return one embedding for one specification")
        facets = self._router.route_from_embedding(specification, response[0])
        boosted = templates_for_facets(self._taxonomy, {facet.facet_id for facet in facets})
        return (
            self._selector.select_from_embedding(
                specification,
                response[0],
                score_boosts={template_id: self._facet_boost for template_id in boosted},
            ),
            facets,
        )
