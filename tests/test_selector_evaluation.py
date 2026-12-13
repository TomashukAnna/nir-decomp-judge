"""Tests for the pure selector-evaluation calculations."""

import json
from pathlib import Path

import pytest

from decomp_judge.requirement_selector import SelectedTemplate
from decomp_judge.selector_evaluation import Comparison, compare, load_config, metrics
from decomp_judge.selector_gold import SelectorGoldItem, load_selector_gold


class StubSelector:
    """Return a fixed prediction while recording the supplied specification."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def select(self, query: str) -> list[SelectedTemplate]:
        self.queries.append(query)
        return [SelectedTemplate("collection.search", rule_matched=True, similarity=1.0)]


def test_compare_reads_only_the_specification_text(tmp_path: Path) -> None:
    source = tmp_path / "requirements"
    train = source / "train"
    train.mkdir(parents=True)
    (train / "train_000001.json").write_text(
        json.dumps({"query": "Users can search a catalog."}), encoding="utf-8"
    )
    selector = StubSelector()
    rows = compare(
        selector,
        [
            SelectorGoldItem(
                task_id="000001",
                template_ids=["collection.search", "collection.browse"],
                uncovered_aspects=[],
            )
        ],
        source,
    )
    assert selector.queries == ["Users can search a catalog."]
    assert rows[0].true_positive == 1
    assert rows[0].false_positive == 0
    assert rows[0].false_negative == 1


def test_metrics_are_micro_aggregated() -> None:
    summary = metrics(
        [
            Comparison("000001", ["a"], ["a", "b"], 1, 1, 0, False),
            Comparison("000002", ["a", "b"], ["a"], 1, 0, 1, False),
        ]
    )
    assert summary["micro_precision"] == 2 / 3
    assert summary["micro_recall"] == 2 / 3
    assert summary["micro_f1"] == 2 / 3
    assert summary["exact_match_rate"] == 0


def test_yaml_config_converts_paths(tmp_path: Path) -> None:
    path = tmp_path / "selector.yaml"
    path.write_text(
        """bank: configs/bank.json
gold: configs/gold.json
source: data/requirements
min_similarity: 0.35
top_k: 8
issue: 0
pr: not-opened
""",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.bank == Path("configs/bank.json")


def test_gold_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    gold = tmp_path / "duplicate.json"
    gold.write_text(
        """[
          {
            "task_id": "000239",
            "template_ids": ["auth.login"],
            "template_ids": ["ui.component_color"],
            "uncovered_aspects": []
          }
        ]""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON key: template_ids"):
        load_selector_gold(gold, root / "configs/requirement-bank.json", root / "data/requirements")
