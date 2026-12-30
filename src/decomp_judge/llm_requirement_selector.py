"""Select bank cards and adapt them to one specification with a single LLM request.

The embedding selector keeps only cards that are lexically close to the specification, so
implicit but important checks (traceability of user choices, own-data isolation, visual
states in the required palette) rarely reach the judge. Here the model sees the whole bank,
chooses applicable cards and rewrites each one into a concrete, statically checkable
criterion that names the colours, entities, roles and actions taken from the specification.
The model never creates requirements outside the bank: every item keeps its card ID.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from decomp_judge.qwen_router import CachedChatClient, ChatClient, OpenAIChatClient
from decomp_judge.requirement_templates import Template, load_bank
from decomp_judge.selector_usage import SelectorUsage, TokenUsage


class LlmRequirementSelectionConfig(BaseModel):
    """Non-secret settings for the LLM-only select-and-adapt variant."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["llm_adapt"]
    bank: Path
    prompt: Path
    api_base: str = Field(min_length=1)
    model: str = Field(min_length=1)
    cache: Path
    min_requirements: int = Field(ge=1)
    max_requirements: int = Field(ge=1)
    timeout_seconds: float = Field(default=1500, gt=0)
    max_tokens: int = Field(default=16384, gt=0)
    max_attempts: int = Field(default=3, gt=0)
    retry_seconds: float = Field(default=120, gt=0)
    stream: bool = False
    max_format_repairs: int = Field(default=2, ge=0)
    # Colour cards crowded out functional checks and produced cosmetic FAILs in the first run.
    visual_requirement_ids: list[str] = Field(default_factory=list)
    max_visual_requirements: int | None = Field(default=None, ge=0)
    allow_external_sources: bool = False
    # Extra applicable cards that a guided judge sees as advice, without a verdict each.
    max_hints: int = Field(default=0, ge=0)
    # Specification-independent cards appended to every checklist without asking the model.
    always_requirements: list[str] = Field(default_factory=list)


class AdaptedItem(BaseModel):
    """One model-produced adaptation before it is checked against the bank."""

    model_config = ConfigDict(extra="forbid")

    requirement_id: str = Field(min_length=1)
    adapted_criterion: str = Field(min_length=1)
    parameters: dict[str, str] = Field(default_factory=dict)
    explicit_in_spec: bool
    implicit_reason: str = ""

    @field_validator("adapted_criterion")
    @classmethod
    def single_line(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("Adapted criterion must not be blank")
        return value


class AdaptedResponse(BaseModel):
    """The JSON object the model must return."""

    model_config = ConfigDict(extra="forbid")

    requirements: list[AdaptedItem]
    hints: list[str] = Field(default_factory=list)


class AdaptedRequirement(BaseModel):
    """A bank card adapted to one specification, traceable to its source card."""

    model_config = ConfigDict(extra="forbid")

    requirement_id: str
    original_criterion: str
    adapted_criterion: str
    parameters: dict[str, str]
    explicit_in_spec: bool
    implicit_reason: str
    rule: str


class Hint(BaseModel):
    """An unadapted bank card passed to a guided judge as advice."""

    model_config = ConfigDict(extra="forbid")

    requirement_id: str
    criteria: str


class AdaptedSelection(BaseModel):
    """Traceable output passed unchanged to every repair-loop iteration."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["llm_adapt"] = "llm_adapt"
    specification_sha256: str
    requirements: list[AdaptedRequirement] = Field(min_length=1)
    hints: list[Hint] = Field(default_factory=list)
    format_repairs: int = Field(default=0, ge=0)
    # Kept for a summary schema shared with the facet-routed selector.
    selected_facets: list[str] = Field(default_factory=list)
    usage: SelectorUsage = Field(default_factory=SelectorUsage)

    def implicit_count(self) -> int:
        """Number of cards the model justified as implied rather than stated."""
        return sum(not item.explicit_in_spec for item in self.requirements)

    def judge_requirements(self) -> list[dict[str, str]]:
        """Give the judge the adapted wording under the original card ID."""
        return [
            {"requirement_id": item.requirement_id, "criteria": item.adapted_criterion}
            for item in self.requirements
        ]


def render_bank(templates: list[Template]) -> str:
    """Compact bank listing: ID, criterion, applicability and verification hints."""
    lines = []
    for item in templates:
        lines.append(
            json.dumps(
                {
                    "id": item.id,
                    "criterion": item.criterion,
                    "applies_when": item.applies_when,
                    "how_to_verify": item.instructions or "",
                    "parameters": item.parameters,
                },
                ensure_ascii=False,
            )
        )
    return "\n".join(lines)


def build_prompt(
    template: str,
    specification: str,
    templates: list[Template],
    config: LlmRequirementSelectionConfig,
) -> str:
    """Fill the versioned prompt file; braces in the specification are left untouched."""
    replacements = {
        "{{SPECIFICATION}}": specification.strip(),
        "{{BANK}}": render_bank(templates),
        "{{MIN_REQUIREMENTS}}": str(config.min_requirements),
        "{{MAX_REQUIREMENTS}}": str(config.max_requirements),
        "{{MAX_HINTS}}": str(config.max_hints),
    }
    prompt = template
    for key, value in replacements.items():
        prompt = prompt.replace(key, value)
    return prompt


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> object:
    """Parse the last JSON object in a reply, tolerating a Markdown fence or a think block."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fenced = _FENCE.findall(text)
    candidate = fenced[-1] if fenced else text
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Reply contains no JSON object")
    return json.loads(candidate[start : end + 1])


def validate_reply(
    text: str, templates: list[Template], config: LlmRequirementSelectionConfig
) -> list[AdaptedRequirement]:
    """Reject unknown or duplicate IDs and counts outside the configured bounds."""
    try:
        response = AdaptedResponse.model_validate(extract_json(text))
    except (ValueError, ValidationError) as exc:
        raise ValueError(f"Invalid JSON structure: {exc}") from exc
    by_id = {item.id: item for item in templates}
    ids = [item.requirement_id for item in response.requirements]
    unknown = sorted(set(ids) - set(by_id))
    if unknown:
        raise ValueError(f"Unknown requirement IDs (use only bank IDs): {unknown}")
    duplicates = sorted({identifier for identifier in ids if ids.count(identifier) > 1})
    if duplicates:
        raise ValueError(f"Each bank card may be used once; duplicated: {duplicates}")
    if not config.min_requirements <= len(ids) <= config.max_requirements:
        raise ValueError(
            f"Return between {config.min_requirements} and {config.max_requirements} "
            f"requirements; got {len(ids)}"
        )
    visual = [identifier for identifier in ids if identifier in config.visual_requirement_ids]
    if config.max_visual_requirements is not None and len(visual) > config.max_visual_requirements:
        raise ValueError(
            f"At most {config.max_visual_requirements} visual cards are allowed; got {visual}"
        )
    return [
        AdaptedRequirement(
            requirement_id=item.requirement_id,
            original_criterion=by_id[item.requirement_id].criterion,
            adapted_criterion=item.adapted_criterion,
            parameters=item.parameters,
            explicit_in_spec=item.explicit_in_spec,
            implicit_reason=item.implicit_reason,
            rule=by_id[item.requirement_id].rule,
        )
        for item in response.requirements
    ]


def select_hints(
    text: str,
    templates: list[Template],
    used: set[str],
    config: LlmRequirementSelectionConfig,
) -> list[Hint]:
    """Keep known, unused hint IDs; advice is optional, so a bad ID is dropped, not retried."""
    by_id = {item.id: item for item in templates}
    proposed = AdaptedResponse.model_validate(extract_json(text)).hints
    kept = [name for name in dict.fromkeys(proposed) if name in by_id and name not in used]
    return [
        Hint(requirement_id=name, criteria=by_id[name].criterion)
        for name in kept[: config.max_hints]
    ]


def always_cards(
    templates: list[Template], used: set[str], config: LlmRequirementSelectionConfig
) -> list[AdaptedRequirement]:
    """Render configured specification-independent cards with their verification hints."""
    by_id = {item.id: item for item in templates}
    unknown = sorted(set(config.always_requirements) - set(by_id))
    if unknown:
        raise ValueError(f"Unknown always_requirements: {unknown}")
    return [
        AdaptedRequirement(
            requirement_id=name,
            original_criterion=by_id[name].criterion,
            adapted_criterion=f"{by_id[name].criterion} {by_id[name].instructions or ''}".strip(),
            parameters={},
            explicit_in_spec=False,
            implicit_reason="Applies to every web application",
            rule=by_id[name].rule,
        )
        for name in config.always_requirements
        if name not in used
    ]


def select_and_adapt(
    specification: str,
    config: LlmRequirementSelectionConfig,
    *,
    chat_client: ChatClient | None = None,
) -> AdaptedSelection:
    """Select and adapt cards; a malformed reply gets a bounded format-repair request."""
    if not specification.strip():
        raise ValueError("Specification must not be blank")
    if config.min_requirements > config.max_requirements:
        raise ValueError("min_requirements must not exceed max_requirements")
    templates = load_bank(config.bank, allow_external=config.allow_external_sources)
    chat = chat_client or OpenAIChatClient(
        api_base=config.api_base,
        model=config.model,
        max_tokens=config.max_tokens,
        timeout_seconds=config.timeout_seconds,
        max_attempts=config.max_attempts,
        retry_seconds=config.retry_seconds,
        stream=config.stream,
    )
    cached = CachedChatClient(chat, model=config.model, api_base=config.api_base, path=config.cache)
    prompt = build_prompt(
        config.prompt.read_text(encoding="utf-8"), specification, templates, config
    )
    reply = cached.complete(prompt)
    repairs = 0
    while True:
        try:
            requirements = validate_reply(reply, templates, config)
            break
        except ValueError as exc:
            if repairs >= config.max_format_repairs:
                raise ValueError(f"Selector reply rejected after {repairs} repairs: {exc}") from exc
            repairs += 1
            reply = cached.complete(
                prompt
                + f"\n\nYOUR PREVIOUS REPLY WAS REJECTED (attempt {repairs}).\nReason: "
                + str(exc)[:1500]
                + "\nPrevious reply:\n"
                + reply[-6000:]
                + "\n\nReturn the corrected JSON object only."
            )
    requirements += always_cards(templates, {i.requirement_id for i in requirements}, config)
    hints = select_hints(reply, templates, {i.requirement_id for i in requirements}, config)
    statistics = getattr(cached, "statistics", None)
    return AdaptedSelection(
        specification_sha256=hashlib.sha256(specification.encode("utf-8")).hexdigest(),
        requirements=requirements,
        hints=hints,
        format_repairs=repairs,
        usage=SelectorUsage(
            router=TokenUsage.from_mapping(statistics() if callable(statistics) else {})
        ),
    )
