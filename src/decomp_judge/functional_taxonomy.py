"""Validate the functional taxonomy used for soft requirement routing."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from decomp_judge.requirement_templates import Template, load_bank


class FunctionalFacet(BaseModel):
    """A reusable capability, independent of an application's domain."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(pattern=r"^[a-z][a-z_]*$")
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)


class FunctionalTaxonomy(BaseModel):
    """Complete mapping from bank cards to one or more functional facets."""

    model_config = ConfigDict(extra="forbid", strict=True)

    version: str = Field(min_length=1)
    facets: list[FunctionalFacet] = Field(min_length=1)
    template_facets: dict[str, list[str]]

    @field_validator("template_facets")
    @classmethod
    def nonempty_mapping(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        if any(
            not template_id.strip() or not facets or len(facets) != len(set(facets))
            for template_id, facets in value.items()
        ):
            raise ValueError("Each template needs a nonempty list of unique facets")
        return value

    @model_validator(mode="after")
    def distinct_facets(self) -> "FunctionalTaxonomy":
        identifiers = [facet.id for facet in self.facets]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Facet IDs must be unique")
        unknown = {
            facet_id
            for template_facets in self.template_facets.values()
            for facet_id in template_facets
        } - set(identifiers)
        if unknown:
            raise ValueError(f"Unknown facet IDs: {sorted(unknown)}")
        return self


def load_taxonomy(path: Path, bank_path: Path) -> FunctionalTaxonomy:
    """Load a complete taxonomy and ensure it covers exactly the current bank."""
    taxonomy = FunctionalTaxonomy.model_validate_json(path.read_text(encoding="utf-8"))
    templates: list[Template] = load_bank(bank_path)
    template_ids = {template.id for template in templates}
    mapped_ids = set(taxonomy.template_facets)
    if mapped_ids != template_ids:
        missing = sorted(template_ids - mapped_ids)
        unknown = sorted(mapped_ids - template_ids)
        raise ValueError(
            f"Taxonomy must map exactly the bank templates; missing={missing}, unknown={unknown}"
        )
    return taxonomy


def templates_for_facets(taxonomy: FunctionalTaxonomy, facet_ids: set[str]) -> set[str]:
    """Return cards related to any predicted facet; no card is rejected here."""
    known = {facet.id for facet in taxonomy.facets}
    unknown = facet_ids - known
    if unknown:
        raise ValueError(f"Unknown facet IDs: {sorted(unknown)}")
    return {
        template_id
        for template_id, template_facets in taxonomy.template_facets.items()
        if facet_ids.intersection(template_facets)
    }


def main() -> None:
    root = Path(".")
    taxonomy = load_taxonomy(
        root / "configs/requirement-functional-taxonomy.json",
        root / "configs/requirement-bank.json",
    )
    print(f"Validated {len(taxonomy.facets)} facets for {len(taxonomy.template_facets)} templates")


if __name__ == "__main__":
    main()
