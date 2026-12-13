"""Tests for selector-study result tracking helpers."""

from decomp_judge.selector_study import flatten_metrics


def test_flatten_metrics_prefixes_each_variant() -> None:
    metrics = flatten_metrics(
        {
            "rules_tfidf": {"metrics": {"micro_f1": 0.5}},
            "qwen_facet_e5": {"metrics": {"micro_f1": 0.75}},
        }
    )
    assert metrics == {
        "rules_tfidf.micro_f1": 0.5,
        "qwen_facet_e5.micro_f1": 0.75,
    }
