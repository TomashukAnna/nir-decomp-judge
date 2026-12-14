"""Tests for the judge-report to repair-request boundary."""

import json
from pathlib import Path

import pytest

from decomp_judge.judge_validator import Requirement
from decomp_judge.repair_request import JudgeReport, build_request, load_report


def requirements() -> list[Requirement]:
    return [
        Requirement(requirement_id="R1", criteria="Create a record"),
        Requirement(requirement_id="R2", criteria="Show a dashboard"),
    ]


def test_build_request_contains_only_failures() -> None:
    report = JudgeReport.model_validate(
        {
            "verdicts": [
                {
                    "requirement_id": "R1",
                    "verdict": "FAIL",
                    "reason": "No submit handler was found",
                    "evidence": [{"file": "src/form.ts", "line_start": 1, "line_end": 4}],
                },
                {
                    "requirement_id": "R2",
                    "verdict": "PASS",
                    "reason": "Dashboard component exists",
                    "evidence": [],
                },
            ]
        }
    )
    request = build_request(requirements(), report)
    assert len(request.failed_requirements) == 1
    assert request.failed_requirements[0].criteria == "Create a record"
    assert request.failed_requirements[0].evidence == [
        {"file": "src/form.ts", "line_start": 1, "line_end": 4}
    ]


def test_build_request_preserves_functional_evidence() -> None:
    report = JudgeReport.model_validate(
        {
            "verdicts": [
                {
                    "requirement_id": "R1",
                    "verdict": "FAIL",
                    "reason": "Control was not visible in the browser",
                    "evidence": [4],
                },
                {
                    "requirement_id": "R2",
                    "verdict": "NA",
                    "reason": "Not applicable",
                    "evidence": [],
                },
            ]
        }
    )
    assert build_request(requirements(), report).failed_requirements[0].evidence == [4]


@pytest.mark.parametrize(
    "verdicts, message",
    [
        (
            [
                {
                    "requirement_id": "R1",
                    "verdict": "PASS",
                    "reason": "Complete",
                    "evidence": [],
                }
            ],
            "no FAIL",
        ),
        (
            [
                {
                    "requirement_id": "R3",
                    "verdict": "FAIL",
                    "reason": "Unknown",
                    "evidence": [],
                }
            ],
            "unknown",
        ),
    ],
)
def test_build_request_rejects_invalid_report(
    verdicts: list[dict[str, object]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_request(requirements(), JudgeReport.model_validate({"verdicts": verdicts}))


def test_load_report_ignores_run_metadata(tmp_path: Path) -> None:
    report_path = tmp_path / "verdicts.json"
    report_path.write_text(
        json.dumps(
            {
                "commit": "a" * 40,
                "functional_run_id": "run",
                "verdicts": [
                    {
                        "requirement_id": "R1",
                        "verdict": "FAIL",
                        "reason": "Missing handler",
                        "evidence": [],
                        "source": "code",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert load_report(report_path).verdicts[0].requirement_id == "R1"
