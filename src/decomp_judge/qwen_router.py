"""Classify functional facets with one constrained Qwen request."""

import json
import os
from hashlib import sha256
from pathlib import Path
from time import sleep
from typing import Protocol

from openai import OpenAI

from decomp_judge.facet_router import RoutedFacet
from decomp_judge.functional_taxonomy import FunctionalTaxonomy
from decomp_judge.selector_usage import TokenUsage


class ChatClient(Protocol):
    """Minimal chat interface for testable constrained routing."""

    def complete(self, prompt: str) -> str: ...


class OpenAIChatClient:
    """OpenAI-compatible client; the key is never written to disk."""

    def __init__(
        self,
        *,
        api_base: str,
        model: str,
        max_tokens: int,
        timeout_seconds: float = 1500,
        max_attempts: int = 3,
        retry_seconds: float = 120,
        stream: bool = False,
    ) -> None:
        key = os.environ.get("LITELLM_API_KEY", "").strip()
        if not key:
            raise ValueError("LITELLM_API_KEY must be set for Qwen routing")
        if max_tokens < 1 or max_attempts < 1 or retry_seconds <= 0:
            raise ValueError("Qwen request settings must be positive")
        self._client = OpenAI(
            base_url=api_base, api_key=key, timeout=timeout_seconds, max_retries=0
        )
        self._model = model
        self._max_tokens = max_tokens
        self._max_attempts = max_attempts
        self._retry_seconds = retry_seconds
        self._stream = stream
        self._requests = 0
        self._retries = 0
        self._usage = TokenUsage()

    def complete(self, prompt: str) -> str:
        for attempt in range(self._max_attempts):
            try:
                self._requests += 1
                self._usage.requests += 1
                if self._stream:
                    chunks: list[str] = []
                    usage_seen = False
                    with self._client.chat.completions.create(
                        model=self._model,
                        temperature=0,
                        max_tokens=self._max_tokens,
                        messages=[{"role": "user", "content": prompt}],
                        stream=True,
                        stream_options={"include_usage": True},
                    ) as stream:
                        for event in stream:
                            if event.usage is not None:
                                self._usage.record_response(event.usage)
                                usage_seen = True
                            if event.choices:
                                chunks.append(event.choices[0].delta.content or "")
                    if not usage_seen:
                        raise ValueError("Streaming response omitted token usage")
                    content = "".join(chunks)
                else:
                    response = self._client.chat.completions.create(
                        model=self._model,
                        temperature=0,
                        max_tokens=self._max_tokens,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    self._usage.record_response(response.usage)
                    content = response.choices[0].message.content or ""
                if not content:
                    raise ValueError("Qwen router returned no text")
                return content
            except Exception as exc:
                if getattr(exc, "status_code", None) != 524 or attempt + 1 == self._max_attempts:
                    raise
                self._retries += 1
                sleep(self._retry_seconds)
        raise AssertionError("Unreachable after exhausting Qwen attempts")

    def statistics(self) -> dict[str, int]:
        """Return non-secret counters for a tracked experiment."""
        result = self._usage.model_dump()
        result["requests"] = self._requests
        result["retries"] = self._retries
        return result


class CachedChatClient:
    """Persist successful router responses so retrying a study does not repeat them."""

    def __init__(self, client: ChatClient, *, model: str, api_base: str, path: Path) -> None:
        self._client = client
        self._model = model
        self._api_base = api_base
        self._path = path
        self._responses: dict[str, str] = {}
        self._hits = 0
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if raw.get("model") == model and raw.get("api_base") == api_base:
                self._responses = raw.get("responses", {})

    def complete(self, prompt: str) -> str:
        key = sha256(prompt.encode("utf-8")).hexdigest()
        if key in self._responses:
            self._hits += 1
            return self._responses[key]
        response = self._client.complete(prompt)
        self._responses[key] = response
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(
                {
                    "model": self._model,
                    "api_base": self._api_base,
                    "responses": self._responses,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return response

    def statistics(self) -> dict[str, int]:
        """Report cache hits plus request counters when the wrapped client exposes them."""
        stats = {"cache_hits": self._hits, "cache_misses": 0}
        statistics = getattr(self._client, "statistics", None)
        if callable(statistics):
            stats.update(statistics())
            stats["cache_hits"] = stats.get("cache_hits", 0) + self._hits
        return stats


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
