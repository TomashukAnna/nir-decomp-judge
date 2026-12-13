"""Classify functional facets with one constrained Qwen request."""

import json
import os
from typing import Protocol

from openai import OpenAI

from decomp_judge.facet_router import RoutedFacet
from decomp_judge.functional_taxonomy import FunctionalTaxonomy


class ChatClient(Protocol):
    """Minimal chat interface for testable constrained routing."""

    def complete(self, prompt: str) -> str: ...


class OpenAIChatClient:
    """OpenAI-compatible client; the key is never written to disk."""

    def __init__(self, *, api_base: str, model: str, timeout_seconds: float = 1500) -> None:
        key = os.environ.get("LITELLM_API_KEY", "").strip()
        if not key:
            raise ValueError("LITELLM_API_KEY must be set for Qwen routing")
        self._client = OpenAI(
            base_url=api_base, api_key=key, timeout=timeout_seconds, max_retries=0
        )
        self._model = model

    def complete(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("Qwen router returned no text")
        return content


class QwenFacetRouter:
    """Return at most three known facets; unknown labels are rejected."""

    def __init__(self, taxonomy: FunctionalTaxonomy) -> None:
        self._taxonomy = taxonomy

    def route(self, specification: str, client: ChatClient) -> list[RoutedFacet]:
        facets = [
            {"id": item.id, "description": item.description} for item in self._taxonomy.facets
        ]
        prompt = (
            "Classify the specification into zero to three functional facets. "
            'Return JSON only: {"facet_ids":[...]}. Choose IDs only from this list.\\n'
            f"FACETS={json.dumps(facets, ensure_ascii=False)}\\nSPECIFICATION={specification}"
        )
        parsed = json.loads(client.complete(prompt))
        identifiers = parsed.get("facet_ids")
        known = {facet.id for facet in self._taxonomy.facets}
        if not isinstance(identifiers, list) or len(identifiers) > 3:
            raise ValueError("Qwen router must return up to three facet_ids")
        if any(not isinstance(item, str) for item in identifiers) or len(set(identifiers)) != len(
            identifiers
        ):
            raise ValueError("Qwen router facet_ids must be unique strings")
        unknown = set(identifiers) - known
        if unknown:
            raise ValueError(f"Qwen router returned unknown facets: {sorted(unknown)}")
        return [RoutedFacet(identifier, 1.0) for identifier in identifiers]
