"""Unit tests for selector usage accounting without provider calls."""

from decomp_judge.selector_usage import SelectorUsage, TokenUsage


def test_records_openai_compatible_usage_and_combines_roles() -> None:
    embedding = TokenUsage(requests=1)
    embedding.record_response({"prompt_tokens": 11, "total_tokens": 11})
    router = TokenUsage(requests=1, cache_hits=2)
    router.record_response(
        {
            "prompt_tokens": 7,
            "completion_tokens": 5,
            "completion_tokens_details": {"reasoning_tokens": 3},
        }
    )

    usage = SelectorUsage(embedding=embedding, router=router)

    assert usage.embedding.total_tokens == 11
    assert usage.router.total_tokens == 12
    assert usage.router.reasoning_tokens == 3
    assert usage.totals().total_tokens == 23
    scope = usage.as_artifact()["scope"]
    assert isinstance(scope, str)
    assert scope.startswith("Provider-reported")
