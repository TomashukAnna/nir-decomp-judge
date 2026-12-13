"""Evaluate the four selector variants against one manual reference set."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol, cast

import mlflow
import yaml
from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.devai_smoke import TrackingSettings, committed_version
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
from decomp_judge.qwen_router import CachedChatClient, ChatClient, OpenAIChatClient, QwenFacetRouter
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
    timeout_seconds: float = Field(default=1500, gt=0)
    qwen_max_tokens: int = Field(default=16384, gt=0)
    qwen_max_attempts: int = Field(default=3, gt=0)
    qwen_retry_seconds: float = Field(default=120, gt=0)
    qwen_cache: Path
    min_similarity: float = Field(ge=-1, le=1)
    top_k: int = Field(ge=1)
    facet_min_similarity: float = Field(ge=-1, le=1)
    facet_top_k: int = Field(ge=1)
    facet_boost: float = Field(ge=0)
    issue: int = Field(ge=0)
    pr: str = Field(min_length=1)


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
        chat: ChatClient,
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

    def statistics(self) -> dict[str, float]:
        """Expose Qwen request and cache statistics when available."""
        statistics = getattr(self.chat, "statistics", None)
        return statistics() if callable(statistics) else {}


def evaluate(
    config: StudyConfig, split: Literal["development", "test"], *, include_qwen: bool = True
) -> dict[str, object]:
    gold = load_selector_gold(
        config.development_gold if split == "development" else config.test_gold,
        config.bank,
        config.source,
    )
    embed = CachedEmbeddingClient(
        OpenAIEmbeddingClient(
            api_base=config.api_base,
            model=config.embedding_model,
            timeout_seconds=config.timeout_seconds,
        ),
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
        qwen = CachedChatClient(
            OpenAIChatClient(
                api_base=config.api_base,
                model=config.qwen_model,
                max_tokens=config.qwen_max_tokens,
                timeout_seconds=config.timeout_seconds,
                max_attempts=config.qwen_max_attempts,
                retry_seconds=config.qwen_retry_seconds,
            ),
            model=config.qwen_model,
            api_base=config.api_base,
            path=config.qwen_cache,
        )
        variants["qwen_facet_e5"] = QwenAdapter(
            base,
            taxonomy,
            embed,
            qwen,
            config.facet_boost,
        )
    results: dict[str, object] = {}
    for name, selector in variants.items():
        rows = compare(selector, gold, config.source)
        summary = metrics(rows)
        summary.update(implicit_metrics(rows, gold))
        record: dict[str, object] = {
            "metrics": summary,
            "comparisons": [row.__dict__ for row in rows],
        }
        if isinstance(selector, QwenAdapter):
            record["router_statistics"] = selector.statistics()
        results[name] = record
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


def flatten_metrics(result: dict[str, object]) -> dict[str, float]:
    """Prefix metrics by selector variant for one unambiguous MLflow run."""
    flattened: dict[str, float] = {}
    for variant, payload in result.items():
        record = cast(dict[str, object], payload)
        summary = cast(dict[str, float], record["metrics"])
        for name, value in summary.items():
            flattened[f"{variant}.{name}"] = value
    return flattened


def run_tracked(config_path: Path, split: Literal["development", "test"], output: Path) -> str:
    """Evaluate all selector variants and save one traceable MLflow result."""
    commit, branch = committed_version(allow_untracked_under=(Path("results"),))
    config_text = config_path.read_text(encoding="utf-8")
    config = load_config(config_path)
    settings = TrackingSettings()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{branch}-selector-study-{split}") as active:
        run_id = str(active.info.run_id)
        mlflow.set_tags(
            {
                "stage": "development" if split == "development" else "final",
                "dataset": f"WebGen-Bench train selector {split} reference",
                "model_family": "rules-tfidf,e5,qwen-router",
                "pr": config.pr,
                "issue": str(config.issue),
                "commit": commit,
                "mlflow.note.content": (
                    "Selector comparison. Each variant receives only the specification and "
                    "requirement bank; manual labels are used only for scoring."
                ),
            }
        )
        mlflow.log_params(
            {
                "commit": commit,
                "seed": settings.seed,
                "split": split,
                "bank": str(config.bank),
                "taxonomy": str(config.taxonomy),
                "gold": str(
                    config.development_gold if split == "development" else config.test_gold
                ),
                "embedding_model": config.embedding_model,
                "qwen_model": config.qwen_model,
                "timeout_seconds": config.timeout_seconds,
                "qwen_max_tokens": config.qwen_max_tokens,
                "qwen_max_attempts": config.qwen_max_attempts,
                "qwen_retry_seconds": config.qwen_retry_seconds,
                "min_similarity": config.min_similarity,
                "top_k": config.top_k,
                "facet_min_similarity": config.facet_min_similarity,
                "facet_top_k": config.facet_top_k,
                "facet_boost": config.facet_boost,
            }
        )
        mlflow.log_text(config_text, "inputs/config.yaml")
        started = perf_counter()
        try:
            result = evaluate(config, split)
        except Exception as exc:
            diagnostic = {
                "error_type": type(exc).__name__,
                "detail": str(exc)[:2000],
                "seconds": perf_counter() - started,
            }
            mlflow.log_dict(diagnostic, "outputs/request-error.json")
            mlflow.set_tag("request_error_type", diagnostic["error_type"])
            raise RuntimeError(f"Selector study failed; see MLflow run {run_id}") from exc
        metrics_payload = flatten_metrics(result)
        qwen_record = cast(dict[str, object], result.get("qwen_facet_e5", {}))
        qwen_statistics = cast(dict[str, float], qwen_record.get("router_statistics", {}))
        metrics_payload.update(
            {f"qwen_router.{name}": value for name, value in qwen_statistics.items()}
        )
        metrics_payload["selector_study.seconds"] = perf_counter() - started
        mlflow.log_metrics(metrics_payload)
        payload = {
            "run_id": run_id,
            "commit": commit,
            "config_path": str(config_path),
            "split": split,
            "seed": settings.seed,
            "results": result,
        }
        output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        mlflow.log_dict(payload, "outputs/selector-study.json")
        return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/selector-study.yaml"))
    parser.add_argument("--split", choices=("development", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"MLflow run: {run_tracked(args.config, args.split, args.output)}")


if __name__ == "__main__":
    main()
