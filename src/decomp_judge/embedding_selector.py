"""Select requirement-bank cards with exact rules and configurable embeddings."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Protocol

import numpy as np
import yaml
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.requirement_selector import SelectedTemplate
from decomp_judge.requirement_templates import Template, load_bank
from decomp_judge.selector_usage import TokenUsage


class EmbeddingConfig(BaseModel):
    """Non-secret settings for one embedding selector."""

    model_config = ConfigDict(extra="forbid")

    bank: Path
    api_base: str = Field(min_length=1)
    model: str = Field(min_length=1)
    cache: Path
    timeout_seconds: float = Field(default=1500, gt=0)
    min_similarity: float = Field(ge=-1, le=1)
    top_k: int = Field(ge=1)


class EmbeddingClient(Protocol):
    """Small interface that keeps selection logic independent of an API SDK."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbeddingClient:
    """Call an OpenAI-compatible embedding endpoint without exposing its key."""

    def __init__(self, *, api_base: str, model: str, timeout_seconds: float = 1500) -> None:
        api_key = os.environ.get("LITELLM_API_KEY", "").strip()
        if not api_key:
            raise ValueError("LITELLM_API_KEY must be set for embedding selection")
        self._client = OpenAI(
            base_url=api_base, api_key=api_key, timeout=timeout_seconds, max_retries=0
        )
        self._model = model
        self._usage = TokenUsage()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a non-empty batch in the original input order."""
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Embedding input must contain nonblank texts")
        self._usage.requests += 1
        response = self._client.embeddings.create(model=self._model, input=texts)
        self._usage.record_response(response.usage)
        return [list(item.embedding) for item in response.data]

    def statistics(self) -> dict[str, int]:
        """Expose provider-reported usage without exposing request content."""
        return self._usage.model_dump()


def load_config(path: Path) -> EmbeddingConfig:
    """Read strict, non-secret selector configuration."""
    return EmbeddingConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def bank_fingerprint(templates: list[Template]) -> str:
    """Fingerprint only the IDs and texts that determine cache validity."""
    payload = [(template.id, template.selector_text) for template in templates]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def cosine_scores(query: list[float], corpus: list[list[float]]) -> list[float]:
    """Return cosine similarities and reject malformed provider responses early."""
    query_array = np.asarray(query, dtype=float)
    corpus_array = np.asarray(corpus, dtype=float)
    if query_array.ndim != 1 or corpus_array.ndim != 2 or corpus_array.shape[1] != query_array.size:
        raise ValueError("Embedding dimensions do not match")
    if not np.isfinite(query_array).all() or not np.isfinite(corpus_array).all():
        raise ValueError("Embeddings must contain finite numbers")
    query_norm = np.linalg.norm(query_array)
    corpus_norms = np.linalg.norm(corpus_array, axis=1)
    if query_norm == 0 or np.any(corpus_norms == 0):
        raise ValueError("Embeddings must not be zero vectors")
    return list((corpus_array @ query_array) / (corpus_norms * query_norm))


class EmbeddingRequirementSelector:
    """Rule-first selector whose semantic layer receives only a spec and bank cards."""

    def __init__(
        self,
        templates: list[Template],
        embeddings: list[list[float]],
        *,
        min_similarity: float,
        top_k: int,
    ) -> None:
        if len(templates) != len(embeddings):
            raise ValueError("Each bank template needs one embedding")
        self._templates = templates
        self._embeddings = embeddings
        self._min_similarity = min_similarity
        self._top_k = top_k

    def select(
        self,
        query: str,
        client: EmbeddingClient,
        *,
        score_boosts: dict[str, float] | None = None,
    ) -> list[SelectedTemplate]:
        """Select exact matches and sufficiently similar bank cards for a new specification."""
        if not query.strip():
            raise ValueError("Query must not be blank")
        query_embedding = client.embed([query])
        if len(query_embedding) != 1:
            raise ValueError("Provider must return one embedding for one query")
        return self.select_from_embedding(query, query_embedding[0], score_boosts=score_boosts)

    def select_from_embedding(
        self,
        query: str,
        query_embedding: list[float],
        *,
        score_boosts: dict[str, float] | None = None,
    ) -> list[SelectedTemplate]:
        """Select cards using one already-computed specification embedding."""
        if not query.strip():
            raise ValueError("Query must not be blank")
        scores = cosine_scores(query_embedding, self._embeddings)
        boosts = score_boosts or {}
        unknown = set(boosts) - {template.id for template in self._templates}
        if unknown:
            raise ValueError(f"Unknown template IDs in score boosts: {sorted(unknown)}")
        rule_matches = {
            template.id
            for template in self._templates
            if any(
                re.search(pattern, query, re.IGNORECASE) for pattern in template.selector_patterns
            )
        }
        ranked = sorted(
            range(len(self._templates)),
            key=lambda index: (
                -(scores[index] + boosts.get(self._templates[index].id, 0.0)),
                self._templates[index].id,
            ),
        )
        vector_matches = {
            self._templates[index].id
            for index in ranked[: self._top_k]
            if scores[index] + boosts.get(self._templates[index].id, 0.0) >= self._min_similarity
        }
        score_by_id = {template.id: scores[index] for index, template in enumerate(self._templates)}
        return [
            SelectedTemplate(
                template_id=template_id,
                rule_matched=template_id in rule_matches,
                similarity=float(score_by_id[template_id]),
            )
            for template_id in sorted(rule_matches | vector_matches)
        ]


def load_or_create_selector(
    config: EmbeddingConfig, client: EmbeddingClient
) -> EmbeddingRequirementSelector:
    """Reuse a compatible local bank cache or embed bank cards once."""
    templates = load_bank(config.bank)
    fingerprint = bank_fingerprint(templates)
    embeddings: list[list[float]] | None = None
    if config.cache.exists():
        cached = json.loads(config.cache.read_text(encoding="utf-8"))
        if (
            cached.get("model") == config.model
            and cached.get("api_base") == config.api_base
            and cached.get("bank_fingerprint") == fingerprint
        ):
            embeddings = cached.get("embeddings")
    if embeddings is None:
        embeddings = client.embed([template.selector_text for template in templates])
        config.cache.parent.mkdir(parents=True, exist_ok=True)
        config.cache.write_text(
            json.dumps(
                {
                    "model": config.model,
                    "api_base": config.api_base,
                    "bank_fingerprint": fingerprint,
                    "template_ids": [template.id for template in templates],
                    "embeddings": embeddings,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return EmbeddingRequirementSelector(
        templates,
        embeddings,
        min_similarity=config.min_similarity,
        top_k=config.top_k,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/embedding-selector.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    client = OpenAIEmbeddingClient(
        api_base=config.api_base, model=config.model, timeout_seconds=config.timeout_seconds
    )
    selected = load_or_create_selector(config, client).select(args.query, client)
    print(json.dumps([item.__dict__ for item in selected], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
