"""Select applicable requirement-bank templates from an English WebGen specification."""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from decomp_judge.requirement_templates import Template, load_bank


@dataclass(frozen=True)
class SelectedTemplate:
    """One selected template with traceable selection evidence."""

    template_id: str
    rule_matched: bool
    similarity: float


class RequirementSelector:
    """Rule-first and TF-IDF selector over bank cards, without LLM calls."""

    def __init__(
        self,
        templates: list[Template],
        *,
        min_similarity: float = 0.35,
        top_k: int = 8,
    ) -> None:
        if not 0.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity must be between 0 and 1")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._templates = templates
        self._min_similarity = min_similarity
        self._top_k = top_k
        self._template_ids = [template.id for template in templates]
        corpus = [template.selector_text for template in templates]
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self._matrix = self._vectorizer.fit_transform(corpus)

    def select(self, query: str) -> list[SelectedTemplate]:
        """Select high-precision rule matches plus top semantically similar templates."""
        if not query.strip():
            raise ValueError("Query must not be blank")
        rule_matches = {
            template.id
            for template in self._templates
            if any(
                re.search(pattern, query, re.IGNORECASE) for pattern in template.selector_patterns
            )
        }
        scores = self._matrix @ self._vectorizer.transform([query]).T
        per_template = dict(
            zip(self._template_ids, np.asarray(scores.todense()).ravel(), strict=True)
        )
        ranked = sorted(
            per_template, key=lambda identifier: (-per_template[identifier], identifier)
        )
        vector_matches = {
            template_id
            for template_id in ranked[: self._top_k]
            if per_template[template_id] >= self._min_similarity
        }
        selected = rule_matches | vector_matches
        return [
            SelectedTemplate(
                template_id=template_id,
                rule_matched=template_id in rule_matches,
                similarity=per_template.get(template_id, 0.0),
            )
            for template_id in sorted(selected)
        ]


def build_selector(
    bank_path: Path,
    *,
    min_similarity: float = 0.35,
    top_k: int = 8,
) -> RequirementSelector:
    """Build the selector from the bank only; source data is not consulted."""
    templates = load_bank(bank_path)
    return RequirementSelector(
        templates,
        min_similarity=min_similarity,
        top_k=top_k,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True)
    parser.add_argument("--bank", type=Path, default=Path("configs/requirement-bank.json"))
    parser.add_argument("--min-similarity", type=float, default=0.35)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    selected = build_selector(
        args.bank, min_similarity=args.min_similarity, top_k=args.top_k
    ).select(args.query)
    print(json.dumps([item.__dict__ for item in selected], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
