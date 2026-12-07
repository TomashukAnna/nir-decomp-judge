"""Validation tests for the manually labelled selector reference set."""

import json
from pathlib import Path

import pytest

from decomp_judge.selector_gold import load_selector_gold


def test_selector_gold_is_independent_and_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    items = load_selector_gold(
        root / "configs/selector-gold-train.json",
        root / "configs/requirement-bank.json",
        root / "data/requirements",
    )
    assert len(items) == 20


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"task_id": "000001"}, "bank source"),
        ({"task_id": "999999"}, "Unknown train task"),
        ({"template_ids": ["not.a.template"]}, "Unknown templates"),
        ({"template_ids": ["auth.login", "auth.login"]}, "Duplicate templates"),
    ],
)
def test_invalid_selector_gold_is_rejected(
    tmp_path: Path, change: dict[str, object], message: str
) -> None:
    root = Path(__file__).resolve().parents[1]
    source = json.loads((root / "configs/selector-gold-train.json").read_text("utf-8"))
    source[0] = {**source[0], **change}
    path = tmp_path / "gold.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_selector_gold(path, root / "configs/requirement-bank.json", root / "data/requirements")
