"""Embed a specification against functional facets for soft requirement routing."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from decomp_judge.embedding_selector import EmbeddingClient, cosine_scores
from decomp_judge.functional_taxonomy import FunctionalTaxonomy


@dataclass(frozen=True)
class RoutedFacet:
    """One functional aspect selected from a specification."""

    facet_id: str
    similarity: float


def taxonomy_fingerprint(taxonomy: FunctionalTaxonomy) -> str:
    """Fingerprint the texts whose embeddings make a facet cache valid."""
    payload = [(facet.id, facet.title, facet.description) for facet in taxonomy.facets]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


class FacetRouter:
    """Choose relevant aspects without excluding any bank cards."""

    def __init__(
        self,
        taxonomy: FunctionalTaxonomy,
        embeddings: list[list[float]],
        *,
        min_similarity: float,
        top_k: int,
    ) -> None:
        if len(taxonomy.facets) != len(embeddings):
            raise ValueError("Each functional facet needs one embedding")
        self._taxonomy = taxonomy
        self._embeddings = embeddings
        self._min_similarity = min_similarity
        self._top_k = top_k

    def route(self, specification: str, client: EmbeddingClient) -> list[RoutedFacet]:
        """Return the strongest functional aspects for one new specification."""
        if not specification.strip():
            raise ValueError("Specification must not be blank")
        response = client.embed([specification])
        if len(response) != 1:
            raise ValueError("Provider must return one embedding for one specification")
        return self.route_from_embedding(specification, response[0])

    def route_from_embedding(
        self, specification: str, specification_embedding: list[float]
    ) -> list[RoutedFacet]:
        """Route from one already-computed specification embedding."""
        if not specification.strip():
            raise ValueError("Specification must not be blank")
        scores = cosine_scores(specification_embedding, self._embeddings)
        ranked = sorted(
            range(len(self._taxonomy.facets)),
            key=lambda index: (-scores[index], self._taxonomy.facets[index].id),
        )
        return [
            RoutedFacet(self._taxonomy.facets[index].id, float(scores[index]))
            for index in ranked[: self._top_k]
            if scores[index] >= self._min_similarity
        ]


def load_or_create_router(
    taxonomy: FunctionalTaxonomy,
    *,
    model: str,
    api_base: str,
    cache: Path,
    min_similarity: float,
    top_k: int,
    client: EmbeddingClient,
) -> FacetRouter:
    """Reuse cached facet embeddings or create them once with the configured model."""
    fingerprint = taxonomy_fingerprint(taxonomy)
    embeddings: list[list[float]] | None = None
    if cache.exists():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if (
            cached.get("model") == model
            and cached.get("api_base") == api_base
            and cached.get("taxonomy_fingerprint") == fingerprint
        ):
            embeddings = cached.get("embeddings")
    if embeddings is None:
        embeddings = client.embed(
            [f"{facet.title}. {facet.description}" for facet in taxonomy.facets]
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps(
                {
                    "model": model,
                    "api_base": api_base,
                    "taxonomy_fingerprint": fingerprint,
                    "facet_ids": [facet.id for facet in taxonomy.facets],
                    "embeddings": embeddings,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return FacetRouter(taxonomy, embeddings, min_similarity=min_similarity, top_k=top_k)
