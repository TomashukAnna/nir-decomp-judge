"""Evaluate the requirement selector against a held-out manual reference set."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import mlflow
import yaml
from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.devai_smoke import TrackingSettings, committed_version
from decomp_judge.requirement_selector import (
    RequirementSelector,
    SelectedTemplate,
    build_selector,
)
from decomp_judge.selector_gold import SelectorGoldItem, load_selector_gold


class EvaluationConfig(BaseModel):
    """Fixed inputs and parameters of one selector evaluation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    bank: Path
    gold: Path
    source: Path
    min_similarity: float = Field(ge=0, le=1)
    top_k: int = Field(ge=1)
    issue: int = Field(ge=0)
    pr: str = Field(min_length=1)


class Selector(Protocol):
    """Minimal interface required by the pure evaluation routine."""

    def select(self, query: str) -> list[SelectedTemplate]: ...


@dataclass(frozen=True)
class Comparison:
    """Prediction and manual reference for one held-out specification."""

    task_id: str
    expected_template_ids: list[str]
    selected_template_ids: list[str]
    true_positive: int
    false_positive: int
    false_negative: int
    exact_match: bool


def load_config(path: Path) -> EvaluationConfig:
    """Load a strict YAML configuration."""
    return EvaluationConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_query(source: Path, task_id: str) -> str:
    """Read only the specification text for a known train task."""
    raw = json.loads((source / "train" / f"train_{task_id}.json").read_text(encoding="utf-8"))
    return str(raw["query"])


def compare(selector: Selector, gold: list[SelectorGoldItem], source: Path) -> list[Comparison]:
    """Apply a selector to held-out specifications without using their labels as input."""
    rows: list[Comparison] = []
    for item in gold:
        selected = selector.select(load_query(source, item.task_id))
        predicted = {row.template_id for row in selected}
        expected = set(item.template_ids)
        rows.append(
            Comparison(
                task_id=item.task_id,
                expected_template_ids=sorted(expected),
                selected_template_ids=sorted(predicted),
                true_positive=len(expected & predicted),
                false_positive=len(predicted - expected),
                false_negative=len(expected - predicted),
                exact_match=expected == predicted,
            )
        )
    return rows


def metrics(rows: list[Comparison]) -> dict[str, float]:
    """Compute micro metrics and exact-match rate from comparison rows."""
    if not rows:
        raise ValueError("At least one comparison is required")
    true_positive = sum(row.true_positive for row in rows)
    false_positive = sum(row.false_positive for row in rows)
    false_negative = sum(row.false_negative for row in rows)
    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tasks": float(len(rows)),
        "true_positive": float(true_positive),
        "false_positive": float(false_positive),
        "false_negative": float(false_negative),
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "exact_match_rate": sum(row.exact_match for row in rows) / len(rows),
        "mean_selected_templates": sum(len(row.selected_template_ids) for row in rows) / len(rows),
    }


def write_results(
    output: Path,
    rows: list[Comparison],
    summary: dict[str, float],
    *,
    run_id: str,
    commit: str,
    config_path: Path,
) -> None:
    """Persist traceable inputs and comparisons without overwriting an earlier run."""
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparisons.json").write_text(
        json.dumps([asdict(row) for row in rows], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "summary.json").write_text(
        json.dumps({"run_id": run_id, "commit": commit, **summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Оценка baseline selector",
        "",
        f"- MLflow run: `{run_id}`",
        f"- Commit: `{commit}`",
        f"- Configuration: `{config_path}`",
        f"- Tasks: {int(summary['tasks'])}",
        f"- Micro precision: {summary['micro_precision']:.3f}",
        f"- Micro recall: {summary['micro_recall']:.3f}",
        f"- Micro F1: {summary['micro_f1']:.3f}",
        f"- Exact match: {summary['exact_match_rate']:.3f}",
        "",
        "`comparisons.json` содержит предсказание и ручной набор шаблонов для каждого ТЗ.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path, output: Path) -> str:
    """Run and track a selector evaluation from a committed checkout."""
    commit, branch = committed_version()
    config = load_config(config_path)
    gold = load_selector_gold(config.gold, config.bank, config.source)
    selector: RequirementSelector = build_selector(
        config.bank, min_similarity=config.min_similarity, top_k=config.top_k
    )
    tracking = TrackingSettings()
    mlflow.set_tracking_uri(tracking.mlflow_tracking_uri)
    mlflow.set_experiment(tracking.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{branch}-selector-baseline") as active:
        run_id = str(active.info.run_id)
        mlflow.set_tags(
            {
                "stage": "baseline",
                "dataset": "WebGen-Bench train held-out selector reference",
                "model_family": "rules+char-tfidf",
                "pr": config.pr,
            }
        )
        mlflow.log_params(
            {
                "commit": commit,
                "seed": tracking.seed,
                "bank": str(config.bank),
                "gold": str(config.gold),
                "source": str(config.source),
                "min_similarity": config.min_similarity,
                "top_k": config.top_k,
                "issue": config.issue,
                "vectorizer": "char_wb:3-5",
            }
        )
        mlflow.log_artifact(str(config_path))
        rows = compare(selector, gold, config.source)
        summary = metrics(rows)
        write_results(output, rows, summary, run_id=run_id, commit=commit, config_path=config_path)
        mlflow.log_metrics(summary)
        mlflow.log_artifacts(str(output))
        return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/selector-evaluation.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"MLflow run: {run(args.config, args.output)}")


if __name__ == "__main__":
    main()
