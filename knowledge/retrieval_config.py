"""Load and validate the frozen deterministic retrieval configuration."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


RETRIEVAL_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "retrieval.v1.json"
REQUIRED_SCORE_WEIGHTS = {
    "evidence_quality",
    "assay_comparability",
    "target_family_match",
    "sequence_similarity",
    "local_site_similarity",
    "length_proximity",
    "charge_proximity",
    "hydropathy_proximity",
    "effect_consistency",
}


def _load_config(path: Path = RETRIEVAL_CONFIG_PATH) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "version",
        "score_weights",
        "evidence_quality_scores",
        "assay_comparability_scores",
        "selection",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError(f"invalid retrieval config keys in {path}")
    for field in (
        "score_weights", "evidence_quality_scores", "assay_comparability_scores"
    ):
        mapping = value[field]
        if not isinstance(mapping, dict) or not mapping or any(
            type(item) not in (int, float) or item < 0 for item in mapping.values()
        ):
            raise ValueError(f"{field} must contain non-negative numeric values")
    if set(value["score_weights"]) != REQUIRED_SCORE_WEIGHTS:
        raise ValueError("retrieval score_weights do not match the V1 scoring function")
    selection = value["selection"]
    if not isinstance(selection, dict) or set(selection) != {
        "max_examples", "max_per_effect", "max_per_source_reference"
    } or any(type(item) is not int or item < 1 for item in selection.values()):
        raise ValueError("retrieval selection limits must be positive integers")
    if not isinstance(value["version"], str) or not value["version"]:
        raise ValueError("retrieval config version must be a non-empty string")
    return value


RETRIEVAL_CONFIG = _load_config()
RETRIEVAL_CONFIG_VERSION = str(RETRIEVAL_CONFIG["version"])


def retrieval_config_snapshot() -> dict[str, Any]:
    return deepcopy(RETRIEVAL_CONFIG)
