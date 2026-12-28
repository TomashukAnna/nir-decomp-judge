"""Offline tests for the recommendation and hybrid judge protocols."""

import json
from pathlib import Path
from typing import Any

import pytest

from decomp_judge.guided_judge import Guidance, guided_prompt, load_hints, validate_guided
from decomp_judge.judge_validator import Requirement
from decomp_judge.repair_pipeline import guided_issues
from decomp_judge.requirement_templates import load_bank

CARD = Requirement(requirement_id="data.export", criteria="Export works")
HINT = Requirement(requirement_id="search.empty_state", criteria="Empty state is shown")


@pytest.fixture
def app(tmp_path: Path) -> Path:
    root = tmp_path / "app"
    root.mkdir()
    (root / "main.js").write_text("one\ntwo\n", encoding="utf-8")
    return root


def _row(identifier: str, **extra: Any) -> dict[str, Any]:
    evidence = [{"file": "main.js", "line_start": 1, "line_end": 2}]
    return {"requirement_id": identifier, "reason": "Because", "evidence": evidence, **extra}


def _reply(verdicts: list[dict[str, Any]], findings: list[dict[str, Any]]) -> str:
    return json.dumps({"verdicts": verdicts, "findings": findings})


def test_prompt_places_cards_by_mode() -> None:
    hybrid = guided_prompt("SPEC", [CARD], Guidance(mode="hybrid", hints=[HINT]), 5)
    recommend = guided_prompt("SPEC", [CARD], Guidance(mode="recommend", hints=[HINT]), 5)
    checklist, advice = hybrid.split("RECOMMENDATIONS")
    assert "data.export" in checklist and "search.empty_state" in advice
    checklist, advice = recommend.split("RECOMMENDATIONS")
    assert "data.export" not in checklist
    assert "data.export" in advice and "search.empty_state" in advice


def test_no_cards_ablation_changes_only_the_advice_list() -> None:
    full = guided_prompt("SPEC", [CARD], Guidance(mode="recommend", hints=[HINT]), 5)
    bare = guided_prompt(
        "SPEC", [CARD], Guidance(mode="recommend", hints=[HINT], use_cards=False), 5
    )
    cards = json.dumps([CARD.model_dump(), HINT.model_dump()], ensure_ascii=False)
    assert bare == full.replace(cards, "[]")
    with pytest.raises(ValueError, match="needs cards"):
        Guidance(mode="hybrid", use_cards=False)


def test_hybrid_needs_every_verdict_and_accepts_findings(app: Path) -> None:
    guidance = Guidance(mode="hybrid", max_findings=1)
    finding = _row("X1", criteria="Reports list sections")
    result = validate_guided(
        _reply([_row("data.export", verdict="PASS")], [finding]), [CARD], app, guidance
    )
    assert [row.requirement_id for row in result.findings] == ["X1"]
    with pytest.raises(ValueError, match="exactly once"):
        validate_guided(
            _reply([_row("other.card", verdict="PASS")], [finding]), [CARD], app, guidance
        )
    with pytest.raises(ValueError, match="at most 1"):
        validate_guided(
            _reply(
                [_row("data.export", verdict="PASS")],
                [finding, {**finding, "requirement_id": "X2"}],
            ),
            [CARD],
            app,
            guidance,
        )


def test_recommend_has_no_verdicts_and_needs_real_evidence(app: Path) -> None:
    guidance = Guidance(mode="recommend")
    assert validate_guided(_reply([], []), [CARD], app, guidance).findings == []
    with pytest.raises(ValueError, match="empty verdicts"):
        validate_guided(_reply([_row("data.export", verdict="PASS")], []), [CARD], app, guidance)
    broken = _row("X1", criteria="C")
    broken["evidence"][0]["line_end"] = 99
    with pytest.raises(ValueError, match="line range"):
        validate_guided(_reply([], [broken]), [CARD], app, guidance)


def test_failures_and_findings_reach_the_coder(tmp_path: Path) -> None:
    path = tmp_path / "verdicts.json"
    path.write_text(
        _reply([_row("data.export", verdict="FAIL")], [_row("X1", criteria="Found")]),
        encoding="utf-8",
    )
    assert [(i.requirement_id, i.criteria) for i in guided_issues([CARD], path)] == [
        ("data.export", "Export works"),
        ("X1", "Found"),
    ]
    path.write_text(_reply([], []), encoding="utf-8")
    assert guided_issues([CARD], path) == []


def test_empty_hints_are_allowed(tmp_path: Path) -> None:
    path = tmp_path / "hints.json"
    path.write_text("[]", encoding="utf-8")
    assert load_hints(path) == []


def test_extended_bank_requires_explicit_external_sources(tmp_path: Path) -> None:
    bank = Path(__file__).resolve().parents[1] / "configs/requirement-bank-v6.json"
    assert len(load_bank(bank, allow_external=True)) == 154
    with pytest.raises(ValueError, match="Non-train"):
        load_bank(bank)
    rows = [json.loads(bank.read_text(encoding="utf-8"))[-1]]
    rows[0]["source_notes"] = {}
    path = tmp_path / "bank.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="linked note"):
        load_bank(path, allow_external=True)


def test_empty_unknown_key_is_ignored_but_unknown_data_is_rejected(app: Path) -> None:
    guidance = Guidance(mode="recommend")
    finding = _row("X1", criteria="Main screen is reachable")
    reply = {"verdicts": [], "findings": [finding], "findings_extra": []}
    result = validate_guided(json.dumps(reply), [CARD], app, guidance)
    assert [row.requirement_id for row in result.findings] == ["X1"]
    with pytest.raises(ValueError, match="findings_extra"):
        validate_guided(json.dumps({**reply, "findings_extra": [finding]}), [CARD], app, guidance)
