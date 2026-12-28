"""Evidence-provider boundary used by the generation pipeline."""

from __future__ import annotations

import hashlib
from typing import Any, Protocol

from generation.validator import canonical_json
from knowledge.features import sequence_features
from knowledge.retrieval_config import RETRIEVAL_CONFIG_VERSION, retrieval_config_snapshot


class EvidenceProvider(Protocol):
    def build_bundle(self, query: dict[str, Any]) -> dict[str, Any]: ...


def finalize_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    value = {key: item for key, item in bundle.items() if key != "bundle_hash"}
    return {
        **value,
        "bundle_hash": hashlib.sha256(canonical_json(value).encode("ascii")).hexdigest(),
    }


class RulesOnlyEvidenceProvider:
    def __init__(self, *, status: str = "KNOWLEDGE_DISABLED", limitation: str | None = None) -> None:
        self.status = status
        self.limitation = limitation

    def build_bundle(self, query: dict[str, Any]) -> dict[str, Any]:
        specificity = "ASSAY_CONTEXT" if query.get("assay_context") else (
            "SPECIES" if query.get("target_species") else "FAMILY_ONLY"
        )
        return finalize_bundle(
            {
                "knowledge_version": None,
                "retrieval_config_version": RETRIEVAL_CONFIG_VERSION,
                "retrieval_config": retrieval_config_snapshot(),
                "query_summary": {
                    "modification_type": query["modification_type"],
                    "target_family": query["target_family"],
                    "assay_specificity": specificity,
                },
                "coverage": {
                    "status": self.status,
                    "eligible_evidence_count": 0,
                    "quality_counts": {},
                    "source_counts": {},
                    "limitations": [self.limitation] if self.limitation else [],
                },
                "parent_features": sequence_features(query["parent_sequence"]),
                "modification_prior": {
                    "evidence_count": 0,
                    "pair_effect_count": 0,
                    "effect_counts": {},
                    "quality_counts": {},
                    "source_counts": {},
                    "evaluation_role_counts": {},
                    "median_delta_log2_mic": None,
                    "mean_direction_consistency": None,
                    "target_family_match": False,
                    "coverage_status": self.status,
                },
                "examples": [],
            }
        )
