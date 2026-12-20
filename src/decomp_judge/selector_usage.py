"""Record provider-reported token usage for requirement selection."""

from pydantic import BaseModel, ConfigDict, Field


class TokenUsage(BaseModel):
    """Non-secret counters for one model role in a selector invocation."""

    model_config = ConfigDict(extra="forbid")

    requests: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)
    usage_events: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    def record_response(self, usage: object | None) -> None:
        """Add one provider usage object without guessing absent token counts."""
        if usage is None:
            return
        input_tokens = _nonnegative_int(usage, "prompt_tokens")
        output_tokens = _nonnegative_int(usage, "completion_tokens")
        total_tokens = _nonnegative_int(usage, "total_tokens")
        details = _value(usage, "completion_tokens_details")
        reasoning_tokens = _nonnegative_int(details, "reasoning_tokens")
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        if all(
            value is None for value in (input_tokens, output_tokens, total_tokens, reasoning_tokens)
        ):
            return
        self.usage_events += 1
        self.input_tokens += input_tokens or 0
        self.output_tokens += output_tokens or 0
        self.reasoning_tokens += reasoning_tokens or 0
        self.total_tokens += total_tokens or 0

    @classmethod
    def from_mapping(cls, value: object) -> "TokenUsage":
        """Convert an optional statistics mapping exposed by a client."""
        if not isinstance(value, dict):
            return cls()
        allowed = cls.model_fields
        return cls.model_validate({key: value[key] for key in allowed if key in value})


class SelectorUsage(BaseModel):
    """Usage split by the embedding and Qwen routing stages."""

    model_config = ConfigDict(extra="forbid")

    embedding: TokenUsage = Field(default_factory=TokenUsage)
    router: TokenUsage = Field(default_factory=TokenUsage)

    def totals(self) -> TokenUsage:
        """Return the selector-wide sum while preserving role-level details."""
        return TokenUsage(
            requests=self.embedding.requests + self.router.requests,
            retries=self.embedding.retries + self.router.retries,
            cache_hits=self.embedding.cache_hits + self.router.cache_hits,
            cache_misses=self.embedding.cache_misses + self.router.cache_misses,
            usage_events=self.embedding.usage_events + self.router.usage_events,
            input_tokens=self.embedding.input_tokens + self.router.input_tokens,
            output_tokens=self.embedding.output_tokens + self.router.output_tokens,
            reasoning_tokens=self.embedding.reasoning_tokens + self.router.reasoning_tokens,
            total_tokens=self.embedding.total_tokens + self.router.total_tokens,
        )

    def as_artifact(self) -> dict[str, object]:
        """Return the persisted selector token artifact schema."""
        return {
            "embedding": self.embedding.model_dump(),
            "router": self.router.model_dump(),
            "totals": self.totals().model_dump(),
            "scope": (
                "Provider-reported usage for selector API responses; cache hits add no tokens."
            ),
        }


def _value(value: object, name: str) -> object | None:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _nonnegative_int(value: object, name: str) -> int | None:
    candidate = _value(value, name)
    return candidate if type(candidate) is int and candidate >= 0 else None
