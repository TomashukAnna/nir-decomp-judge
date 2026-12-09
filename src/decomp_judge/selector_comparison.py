"""Compare selector predictions against one fixed manual reference set."""

from dataclasses import dataclass

from decomp_judge.selector_evaluation import Comparison, compare, metrics
from decomp_judge.selector_gold import SelectorGoldItem


@dataclass(frozen=True)
class NamedSelector:
    """A selector variant with a stable experimental name."""

    name: str
    selector: object


def compare_variants(
    variants: list[NamedSelector], gold: list[SelectorGoldItem], source: object
) -> dict[str, dict[str, float]]:
    """Compute identical metrics for each adapter exposing select(query)."""
    result: dict[str, dict[str, float]] = {}
    for variant in variants:
        selector = variant.selector
        if not hasattr(selector, "select"):
            raise ValueError(f"{variant.name} does not implement select")
        rows: list[Comparison] = compare(selector, gold, source)  # type: ignore[arg-type]
        result[variant.name] = metrics(rows)
    return result
