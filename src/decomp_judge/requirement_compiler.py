"""Compile bank-selected general requirements into a judge input without an LLM."""

import argparse
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.requirement_selector import SelectedTemplate, build_selector
from decomp_judge.requirement_templates import Template, load_bank


class CompiledRequirement(BaseModel):
    """One reusable bank card routed to the appropriate judge stage."""

    model_config = ConfigDict(extra="forbid", strict=True)

    requirement_id: str = Field(min_length=1)
    criteria: str = Field(min_length=1)
    route: str = Field(pattern=r"^(code|llm)$")
    template_id: str = Field(min_length=1)
    selected_by_rule: bool
    similarity: float = Field(ge=0, le=1)


def compile_requirements(
    specification: str,
    templates: list[Template],
    selected: list[SelectedTemplate],
) -> list[CompiledRequirement]:
    """Use only selected bank cards; task-specific values stay in the specification."""
    if not specification.strip():
        raise ValueError("Specification must not be blank")
    by_id = {template.id: template for template in templates}
    if not selected:
        raise ValueError("Selector returned no requirement templates")
    return [
        CompiledRequirement(
            requirement_id=item.template_id,
            criteria=by_id[item.template_id].selector_text,
            route=by_id[item.template_id].rule,
            template_id=item.template_id,
            selected_by_rule=item.rule_matched,
            similarity=item.similarity,
        )
        for item in selected
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--bank", type=Path, default=Path("configs/requirement-bank.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-similarity", type=float, default=0.35)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    specification = args.spec.read_text(encoding="utf-8")
    templates = load_bank(args.bank)
    selected = build_selector(
        args.bank, min_similarity=args.min_similarity, top_k=args.top_k
    ).select(specification)
    compiled = compile_requirements(specification, templates, selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    args.output.write_text(
        json.dumps([item.model_dump() for item in compiled], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Compiled {len(compiled)} requirements: {args.output}")


if __name__ == "__main__":
    main()
