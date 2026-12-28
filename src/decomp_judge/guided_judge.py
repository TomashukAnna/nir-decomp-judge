"""Judge protocols that treat bank cards as advice instead of a closed checklist.

`recommend` gives every selected card as advice and collects free findings only.
`hybrid` keeps one PASS/FAIL/NA verdict per checklist card, which preserves the
decomposition, and additionally accepts findings outside the checklist.
"""

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from decomp_judge.judge_validator import (
    Evidence,
    Judgment,
    Requirement,
    Verdict,
    load_requirements,
    validate_evidence,
    validate_judgment,
)

JudgeMode = Literal["strict", "recommend", "hybrid"]


class Guidance(BaseModel):
    """Advice and limits that extend a strict judge run."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["recommend", "hybrid"]
    hints: list[Requirement] = Field(default_factory=list)
    max_findings: int = Field(default=8, ge=1)
    use_cards: bool = True

    @model_validator(mode="after")
    def checklist_needs_cards(self) -> "Guidance":
        """Only advice can be withheld: a checklist without cards has nothing to judge."""
        if self.mode == "hybrid" and not self.use_cards:
            raise ValueError("hybrid mode needs cards")
        return self


class Finding(BaseModel):
    """A specification violation that is not a checklist verdict."""

    model_config = ConfigDict(extra="forbid")

    requirement_id: str = Field(pattern=r"^X[1-9][0-9]*$")
    criteria: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)

    @field_validator("reason")
    @classmethod
    def one_line(cls, text: str) -> str:
        if not text.strip() or re.search(r"[\r\n]", text):
            raise ValueError("reason must be one nonempty line")
        return text


class GuidedJudgment(BaseModel):
    """Checklist verdicts (empty in `recommend` mode) plus free findings."""

    model_config = ConfigDict(extra="forbid")

    verdicts: list[Verdict]
    findings: list[Finding]


def load_hints(path: Path) -> list[Requirement]:
    """Load optional advice; an empty list is valid, unlike an empty checklist."""
    if json.loads(path.read_text(encoding="utf-8")) == []:
        return []
    return load_requirements(path)


def load_guided(path: Path) -> GuidedJudgment:
    """Load a judgment that was validated when it was saved."""
    return GuidedJudgment.model_validate_json(path.read_text(encoding="utf-8"))


def guided_prompt(
    specification: str, requirements: list[Requirement], guidance: Guidance, max_steps: int
) -> str:
    """Place the same selected cards in the checklist or in the advice section.

    With `use_cards` off the prompt keeps its form but the advice list is empty: the
    ablation that separates the effect of the cards from the effect of the instruction.
    """
    checklist = requirements if guidance.mode == "hybrid" else []
    advice = guidance.hints if guidance.mode == "hybrid" else [*requirements, *guidance.hints]
    if not guidance.use_cards:
        advice = []

    def render(rows: list[Requirement]) -> str:
        return json.dumps([row.model_dump() for row in rows], ensure_ascii=False)

    return (
        f"SPECIFICATION\n{specification}\n\nCHECKLIST\n{render(checklist)}"
        f"\n\nRECOMMENDATIONS\n{render(advice)}"
        "\n\nInspect the current application directory using file tools. "
        "Return the judgment JSON required by your instruction: one verdict per CHECKLIST ID "
        f"and at most {guidance.max_findings} findings. "
        f"You have a budget of {max_steps} agent iterations. "
        "Finish with the judgment JSON before exhausting this budget."
    )


def drop_empty_extras(raw: str) -> str:
    """Drop unknown top-level keys that carry no data; unknown data still fails validation."""
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        return raw
    known = GuidedJudgment.model_fields
    return json.dumps(
        {k: v for k, v in payload.items() if k in known or v not in (None, "", [], {})},
        ensure_ascii=False,
    )


def validate_guided(
    raw: str, requirements: list[Requirement], app: Path, guidance: Guidance
) -> GuidedJudgment:
    """Apply the strict checklist protocol to verdicts and bound the findings."""
    result = GuidedJudgment.model_validate_json(drop_empty_extras(raw))
    if guidance.mode == "hybrid":
        checklist = Judgment(verdicts=result.verdicts)
        validate_judgment(checklist.model_dump_json(), requirements, app)
    elif result.verdicts:
        raise ValueError("CHECKLIST is empty: return an empty verdicts list")
    identifiers = [row.requirement_id for row in result.findings]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Finding IDs must be unique")
    if len(identifiers) > guidance.max_findings:
        raise ValueError(f"Return at most {guidance.max_findings} findings")
    for row in result.findings:
        validate_evidence(row.evidence, app)
    return result
