"""Evaluate the four selector variants against one manual reference set."""

import argparse
import json
from pathlib import Path
from typing import Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.embedding_cache import CachedEmbeddingClient
from decomp_judge.embedding_selector import (
    EmbeddingClient,
    EmbeddingConfig,
    OpenAIEmbeddingClient,
    load_or_create_selector,
)
from decomp_judge.facet_router import load_or_create_router
from decomp_judge.faceted_selector import FacetedRequirementSelector
from decomp_judge.functional_taxonomy import FunctionalTaxonomy, load_taxonomy, templates_for_facets
from decomp_judge.qwen_router import OpenAIChatClient, QwenFacetRouter
from decomp_judge.requirement_selector import SelectedTemplate, build_selector
from decomp_judge.selector_evaluation import Comparison, compare, metrics
from decomp_judge.selector_gold import SelectorGoldItem, load_selector_gold


class StudyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bank: Path
    taxonomy: Path
    development_gold: Path
    test_gold: Path
    source: Path
    api_base: str
    embedding_model: str
    qwen_model: str
    embedding_cache: Path
    min_similarity: float = Field(ge=-1, le=1)
    top_k: int = Field(ge=1)
    facet_min_similarity: float = Field(ge=-1, le=1)
    facet_top_k: int = Field(ge=1)
    facet_boost: float = Field(ge=0)


class ClientSelectable(Protocol):
    def select(
        self,
        query: str,
        client: EmbeddingClient,
        *,
        score_boosts: dict[str, float] | None = None,
    ) -> list[SelectedTemplate]: ...


class Selectable(Protocol):
    def select(self, query: str) -> list[SelectedTemplate]: ...


def load_config(path: Path) -> StudyConfig:
    return StudyConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


class E5Adapter:
    def __init__(self, selector: ClientSelectable, client: EmbeddingClient) -> None:
        self.selector, self.client = selector, client

    def select(self, query: str) -> list[SelectedTemplate]:
        return self.selector.select(query, self.client)


class FacetAdapter:
    def __init__(self, selector: FacetedRequirementSelector, client: EmbeddingClient) -> None:
        self.selector, self.client = selector, client

    def select(self, query: str) -> list[SelectedTemplate]:
        selected, _facets = self.selector.select(query, self.client)
        return selected


class QwenAdapter:
    def __init__(
        self,
        selector: ClientSelectable,
        taxonomy: FunctionalTaxonomy,
        embed: EmbeddingClient,
        chat: OpenAIChatClient,
        boost: float,
    ) -> None:
        self.selector, self.taxonomy, self.embed, self.chat, self.boost = (
            selector,
            taxonomy,
            embed,
            chat,
            boost,
        )

    def select(self, query: str) -> list[SelectedTemplate]:
        facets = QwenFacetRouter(self.taxonomy).route(query, self.chat)
        boosted = templates_for_facets(self.taxonomy, {item.facet_id for item in facets})
        return self.selector.select(
            query, self.embed, score_boosts={item: self.boost for item in boosted}
        )


def evaluate(
    config: StudyConfig, split: Literal["development", "test"], *, include_qwen: bool = True
) -> dict[str, object]:
    gold = load_selector_gold(
        config.development_gold if split == "development" else config.test_gold,
        config.bank,
        config.source,
    )
    embed = CachedEmbeddingClient(
        OpenAIEmbeddingClient(api_base=config.api_base, model=config.embedding_model),
        model=config.embedding_model,
        api_base=config.api_base,
        path=config.embedding_cache,
    )
    base = load_or_create_selector(
        EmbeddingConfig(
            bank=config.bank,
            api_base=config.api_base,
            model=config.embedding_model,
            cache=Path("data/selector-cache/bank-e5.json"),
            min_similarity=config.min_similarity,
            top_k=config.top_k,
        ),
        embed,
    )
    taxonomy = load_taxonomy(config.taxonomy, config.bank)
    router = load_or_create_router(
        taxonomy,
        model=config.embedding_model,
        api_base=config.api_base,
        cache=Path("data/selector-cache/facets-e5.json"),
        min_similarity=config.facet_min_similarity,
        top_k=config.facet_top_k,
        client=embed,
    )
    variants: dict[str, Selectable] = {
        "rules_tfidf": build_selector(config.bank, min_similarity=1.0, top_k=config.top_k),
        "global_e5": E5Adapter(base, embed),
        "facet_e5": FacetAdapter(
            FacetedRequirementSelector(base, router, taxonomy, facet_boost=config.facet_boost),
            embed,
        ),
    }
    if include_qwen:
        variants["qwen_facet_e5"] = QwenAdapter(
            base,
            taxonomy,
            embed,
            OpenAIChatClient(api_base=config.api_base, model=config.qwen_model),
            config.facet_boost,
        )
    results: dict[str, object] = {}
    for name, selector in variants.items():
        rows = compare(selector, gold, config.source)
        summary = metrics(rows)
        summary.update(implicit_metrics(rows, gold))
        results[name] = {
            "metrics": summary,
            "comparisons": [row.__dict__ for row in rows],
        }
    return results


def implicit_metrics(rows: list[Comparison], gold: list[SelectorGoldItem]) -> dict[str, float]:
    """Report coverage of manually marked non-obvious bank cards."""
    expected = {item.task_id: set(item.implicit_template_ids) for item in gold}
    true_positive = 0
    false_negative = 0
    for row in rows:
        needed = expected[row.task_id]
        selected = set(row.selected_template_ids)
        true_positive += len(needed & selected)
        false_negative += len(needed - selected)
    return {
        "implicit_true_positive": float(true_positive),
        "implicit_false_negative": float(false_negative),
        "implicit_recall": true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/selector-study.yaml"))
    parser.add_argument("--split", choices=("development", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(load_config(args.config), args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
