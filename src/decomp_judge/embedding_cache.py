"""Persistent non-secret cache for embedding vectors."""

import hashlib
import json
from pathlib import Path

from decomp_judge.embedding_selector import EmbeddingClient


class CachedEmbeddingClient:
    """Cache embeddings by model, endpoint and exact text to avoid repeat API calls."""

    def __init__(self, client: EmbeddingClient, *, model: str, api_base: str, path: Path) -> None:
        self._client = client
        self._model = model
        self._api_base = api_base
        self._path = path
        self._vectors: dict[str, list[float]] = {}
        self._hits = 0
        self._misses = 0
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if raw.get("model") == model and raw.get("api_base") == api_base:
                self._vectors = raw.get("vectors", {})

    def embed(self, texts: list[str]) -> list[list[float]]:
        keys = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
        missing = [text for text, key in zip(texts, keys, strict=True) if key not in self._vectors]
        self._hits += len(texts) - len(missing)
        self._misses += len(missing)
        if missing:
            vectors = self._client.embed(missing)
            for text, vector in zip(missing, vectors, strict=True):
                self._vectors[hashlib.sha256(text.encode()).hexdigest()] = vector
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                json.dumps(
                    {"model": self._model, "api_base": self._api_base, "vectors": self._vectors}
                ),
                encoding="utf-8",
            )
        return [self._vectors[key] for key in keys]

    def statistics(self) -> dict[str, int]:
        """Combine local cache counters with wrapped provider usage when available."""
        statistics = getattr(self._client, "statistics", None)
        raw = statistics() if callable(statistics) else {}
        result = {key: value for key, value in raw.items() if type(value) is int and value >= 0}
        result["cache_hits"] = result.get("cache_hits", 0) + self._hits
        result["cache_misses"] = result.get("cache_misses", 0) + self._misses
        return result
