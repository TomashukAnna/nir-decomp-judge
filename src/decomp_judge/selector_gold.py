"""Validate the manual train-only reference set for requirement selection."""

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.requirement_templates import Template, load_bank


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build one JSON object and reject keys that JSON would otherwise overwrite."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


class SelectorGoldItem(BaseModel):
    """One specification with manually accepted bank templates."""

    model_config = ConfigDict(extra="forbid", strict=True)

    task_id: str = Field(pattern=r"^\d{6}$")
    template_ids: list[str] = Field(min_length=1)
    explicit_template_ids: list[str] = Field(default_factory=list)
    implicit_template_ids: list[str] = Field(default_factory=list)
    uncovered_aspects: list[str]


def load_selector_gold(path: Path, bank_path: Path, source_path: Path) -> list[SelectorGoldItem]:
    """Load a reference set that is independent from template source tasks."""
    raw = json.loads(path.read_text("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    items = [SelectorGoldItem.model_validate(row) for row in raw]
    if len(items) != len({item.task_id for item in items}):
        raise ValueError("Selector gold needs unique task IDs")

    templates: list[Template] = load_bank(bank_path, source_path)
    by_id = {template.id: template for template in templates}
    source_tasks = {
        source_id.removeprefix("webgen-train-").split("-", maxsplit=1)[0]
        for template in templates
        for source_id in template.source_ids
    }
    available_tasks = {
        path.stem.removeprefix("train_") for path in (source_path / "train").glob("*.json")
    }

    for item in items:
        if item.task_id not in available_tasks:
            raise ValueError(f"Unknown train task: {item.task_id}")
        if item.task_id in source_tasks:
            raise ValueError(f"Selector gold task is a bank source: {item.task_id}")
        if len(item.template_ids) != len(set(item.template_ids)):
            raise ValueError(f"Duplicate templates for task: {item.task_id}")
        labelled = set(item.explicit_template_ids) | set(item.implicit_template_ids)
        if labelled and labelled != set(item.template_ids):
            raise ValueError(
                f"Explicit and implicit labels must partition templates for {item.task_id}"
            )
        if set(item.explicit_template_ids) & set(item.implicit_template_ids):
            raise ValueError(f"Duplicate explicit/implicit labels for {item.task_id}")
        unknown = set(item.template_ids) - set(by_id)
        if unknown:
            raise ValueError(f"Unknown templates for {item.task_id}: {sorted(unknown)}")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=Path("configs/selector-gold-train.json"))
    parser.add_argument("--bank", type=Path, default=Path("configs/requirement-bank.json"))
    parser.add_argument("--source", type=Path, default=Path("data/requirements"))
    args = parser.parse_args()
    print(f"Validated {len(load_selector_gold(args.gold, args.bank, args.source))} selector tasks")


if __name__ == "__main__":
    main()
