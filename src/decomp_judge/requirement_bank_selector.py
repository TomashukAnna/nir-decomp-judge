"""Select a fixed judge checklist from the reusable requirement bank."""

import hashlib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.embedding_cache import CachedEmbeddingClient
from decomp_judge.embedding_selector import (
    EmbeddingClient,
    EmbeddingConfig,
    OpenAIEmbeddingClient,
    load_or_create_selector,
)
from decomp_judge.functional_taxonomy import load_taxonomy, templates_for_facets
from decomp_judge.qwen_router import CachedChatClient, ChatClient, OpenAIChatClient, QwenFacetRouter
from decomp_judge.requirement_selector import SelectedTemplate
from decomp_judge.requirement_templates import Template, load_bank
from decomp_judge.selector_usage import SelectorUsage, TokenUsage


class RequirementSelectionConfig(BaseModel):
    """Non-secret settings for the selected Qwen + facet + E5 variant."""

    model_config = ConfigDict(extra="forbid")

    bank: Path
    taxonomy: Path
    api_base: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    qwen_model: str = Field(min_length=1)
    embedding_cache: Path
    qwen_cache: Path
    timeout_seconds: float = Field(default=1500, gt=0)
    qwen_max_tokens: int = Field(default=16384, gt=0)
    qwen_max_attempts: int = Field(default=3, gt=0)
    qwen_retry_seconds: float = Field(default=120, gt=0)
    min_similarity: float = Field(ge=-1, le=1)
    top_k: int = Field(ge=1)
    facet_boost: float = Field(ge=0)


class SelectedRequirement(BaseModel):
    """A bank card selected before a particular application's first judgment."""

    model_config = ConfigDict(extra="forbid")

    requirement_id: str
    criteria: str
    rule: str
    checker_status: str
    rule_matched: bool
    similarity: float


class RequirementSelection(BaseModel):
    """Traceable output passed unchanged to every repair-loop iteration."""

    model_config = ConfigDict(extra="forbid")

    specification_sha256: str
    selected_facets: list[str]
    requirements: list[SelectedRequirement] = Field(min_length=1)
    usage: SelectorUsage = Field(default_factory=SelectorUsage)

    def judge_requirements(self) -> list[dict[str, str]]:
        """Return the deliberately small input schema accepted by the judge."""
        return [
            {"requirement_id": item.requirement_id, "criteria": item.criteria}
            for item in self.requirements
        ]


def select_requirements(
    specification: str,
    config: RequirementSelectionConfig,
    *,
    embedding_client: EmbeddingClient | None = None,
    chat_client: ChatClient | None = None,
) -> RequirementSelection:
    """Select cards using only a specification and the train-derived bank."""
    if not specification.strip():
        raise ValueError("Specification must not be blank")
    embedding = embedding_client or OpenAIEmbeddingClient(
        api_base=config.api_base,
        model=config.embedding_model,
        timeout_seconds=config.timeout_seconds,
    )
    cached_embedding = CachedEmbeddingClient(
        embedding,
        model=config.embedding_model,
        api_base=config.api_base,
        path=config.embedding_cache,
    )
    templates = load_bank(config.bank)
    selector = load_or_create_selector(
        EmbeddingConfig(
            bank=config.bank,
            api_base=config.api_base,
            model=config.embedding_model,
            cache=config.embedding_cache.parent / "bank-e5.json",
            min_similarity=config.min_similarity,
            top_k=config.top_k,
        ),
        cached_embedding,
    )
    taxonomy = load_taxonomy(config.taxonomy, config.bank)
    chat = chat_client or OpenAIChatClient(
        api_base=config.api_base,
        model=config.qwen_model,
        max_tokens=config.qwen_max_tokens,
        timeout_seconds=config.timeout_seconds,
        max_attempts=config.qwen_max_attempts,
        retry_seconds=config.qwen_retry_seconds,
    )
    cached_chat = CachedChatClient(
        chat,
        model=config.qwen_model,
        api_base=config.api_base,
        path=config.qwen_cache,
    )
    facets = QwenFacetRouter(taxonomy).route(specification, cached_chat)
    boosted = templates_for_facets(taxonomy, {item.facet_id for item in facets})
    selected = selector.select(
        specification,
        cached_embedding,
        score_boosts={identifier: config.facet_boost for identifier in boosted},
    )
    return RequirementSelection(
        specification_sha256=hashlib.sha256(specification.encode("utf-8")).hexdigest(),
        selected_facets=[item.facet_id for item in facets],
        requirements=_selected_cards(selected, templates),
        usage=SelectorUsage(
            embedding=_client_usage(cached_embedding),
            router=_client_usage(cached_chat),
        ),
    )


def _selected_cards(
    selected: list[SelectedTemplate], templates: list[Template]
) -> list[SelectedRequirement]:
    by_id = {template.id: template for template in templates}
    return [
        SelectedRequirement(
            requirement_id=item.template_id,
            criteria=by_id[item.template_id].criterion,
            rule=by_id[item.template_id].rule,
            checker_status=by_id[item.template_id].checker_status or "planned",
            rule_matched=item.rule_matched,
            similarity=item.similarity,
        )
        for item in selected
    ]


def _client_usage(client: object) -> TokenUsage:
    """Return zero usage for test doubles and clients without accounting support."""
    statistics = getattr(client, "statistics", None)
    return TokenUsage.from_mapping(statistics() if callable(statistics) else {})
