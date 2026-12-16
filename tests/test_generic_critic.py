"""Validation tests for the no-bank generic critic protocol."""

import json
from pathlib import Path

import pytest

from decomp_judge.generic_critic import GenericCriticSettings, build_prompt, validate_critique


def test_empty_critique_is_valid(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "main.txt").write_text("one\n", encoding="utf-8")
    result = validate_critique('{"failed_requirements":[]}', app, 8)
    assert result.failed_requirements == []


def test_critique_requires_generated_ids_and_valid_evidence(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "main.txt").write_text("one\ntwo\n", encoding="utf-8")
    valid = json.dumps(
        {
            "failed_requirements": [
                {
                    "requirement_id": "G1",
                    "criteria": "The form submits data.",
                    "reason": "No submit handler is present.",
                    "evidence": [{"file": "main.txt", "line_start": 1, "line_end": 2}],
                }
            ]
        }
    )
    assert len(validate_critique(valid, app, 8).failed_requirements) == 1
    invalid = json.loads(valid)
    invalid["failed_requirements"][0]["requirement_id"] = "R1"
    with pytest.raises(ValueError, match="G1"):
        validate_critique(json.dumps(invalid), app, 8)
    invalid = json.loads(valid)
    invalid["failed_requirements"][0]["evidence"][0]["file"] = "missing.txt"
    with pytest.raises(ValueError, match="does not exist"):
        validate_critique(json.dumps(invalid), app, 8)


def test_prompt_contains_no_prepared_requirements() -> None:
    prompt = build_prompt("Implement a survey.", GenericCriticSettings(max_steps=7, max_issues=3))
    assert "Implement a survey." in prompt
    assert "requirement bank" in prompt
    assert "REQUIREMENTS" not in prompt
