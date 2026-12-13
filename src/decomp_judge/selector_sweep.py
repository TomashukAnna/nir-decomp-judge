"""Sweep E5 selector thresholds locally after embeddings have been cached."""

import argparse
import json
from pathlib import Path
from typing import cast

import yaml
from pydantic import BaseModel, ConfigDict, Field

from decomp_judge.selector_study import evaluate, load_config


class SweepConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_similarity: list[float] = Field(min_length=1)
    facet_boost: list[float] = Field(min_length=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("configs/selector-study.yaml"))
    parser.add_argument("--sweep", type=Path, default=Path("configs/selector-sweep.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = load_config(args.study)
    grid = SweepConfig.model_validate(yaml.safe_load(args.sweep.read_text(encoding="utf-8")))
    rows: list[dict[str, object]] = []
    for threshold in grid.min_similarity:
        for boost in grid.facet_boost:
            config = base.model_copy(update={"min_similarity": threshold, "facet_boost": boost})
            result = evaluate(config, "development", include_qwen=False)
            for name in ("global_e5", "facet_e5"):
                variant = cast(dict[str, object], result[name])
                metrics = cast(dict[str, float], variant["metrics"])
                rows.append(
                    {
                        "variant": name,
                        "min_similarity": threshold,
                        "facet_boost": boost,
                        **metrics,
                    }
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
