"""Build a strict repair request from a requirements list and a judge report."""

import argparse
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator

from decomp_judge.judge_validator import Requirement, RequirementId, load_requirements
from decomp_judge.repair_coder import RepairIssue, RepairRequest


class ReportVerdict(BaseModel):
    """Subset of a code or functional judge verdict needed for a repair hand-off."""

    model_config = ConfigDict(extra="ignore")
    requirement_id: RequirementId
    verdict: Literal["PASS", "FAIL", "NA", "UNRESOLVED"]
    reason: StrictStr = Field(min_length=1)
    evidence: list[dict[str, object] | StrictInt] = Field(default_factory=list)

    @field_validator("reason")
    @classmethod
    def one_line_reason(cls, value: str) -> str:
        if "\n" in value or "\r" in value:
            raise ValueError("reason must be one line")
        return value


class JudgeReport(BaseModel):
    """Top-level report shape shared by static and two-stage judge outputs."""

    model_config = ConfigDict(extra="ignore")
    verdicts: list[ReportVerdict] = Field(min_length=1)


def id_key(value: RequirementId) -> tuple[type[str] | type[int], str | int]:
    """Keep numeric and textual requirement identifiers distinct."""
    return type(value), value


def build_request(requirements: list[Requirement], report: JudgeReport) -> RepairRequest:
    """Select only failed verdicts and attach their canonical criteria."""
    criteria = {id_key(row.requirement_id): row.criteria for row in requirements}
    seen: set[tuple[type[str] | type[int], str | int]] = set()
    failed: list[RepairIssue] = []
    for verdict in report.verdicts:
        key = id_key(verdict.requirement_id)
        if key not in criteria:
            raise ValueError("Judge report contains an unknown requirement ID")
        if key in seen:
            raise ValueError("Judge report contains duplicate requirement IDs")
        seen.add(key)
        if verdict.verdict == "FAIL":
            failed.append(
                RepairIssue(
                    requirement_id=verdict.requirement_id,
                    criteria=criteria[key],
                    reason=verdict.reason,
                    evidence=verdict.evidence,
                )
            )
    if not failed:
        raise ValueError("Judge report has no FAIL verdicts to repair")
    return RepairRequest(failed_requirements=failed)


def load_report(path: Path) -> JudgeReport:
    """Load a report without trusting fields irrelevant to repair."""
    return JudgeReport.model_validate_json(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--verdicts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite: {args.output}")
    request = build_request(load_requirements(args.requirements), load_report(args.verdicts))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(request.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(
        f"Repair request saved: {args.output}; "
        f"failed requirements: {len(request.failed_requirements)}"
    )


if __name__ == "__main__":
    main()
