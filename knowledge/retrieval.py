"""Interpretable deterministic retrieval and EvidenceBundle construction."""

from __future__ import annotations

import json
import statistics
import threading
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from generation.validator import LocalSchemaValidator
from knowledge.evidence import finalize_bundle
from knowledge.features import HYDROPATHY, operation_positions, sequence_features
from knowledge.retrieval_config import RETRIEVAL_CONFIG_VERSION, retrieval_config_snapshot
from knowledge.similarity import global_alignment
from knowledge.store import KnowledgeStore


SCHEMA_ROOT = Path(__file__).resolve().parent / "schemas"
QUERY_SCHEMA = SCHEMA_ROOT / "evidence-query.schema.json"
BUNDLE_SCHEMA = SCHEMA_ROOT / "evidence-bundle.schema.json"


def _mean_hydropathy(sequence: str) -> float:
    return sum(HYDROPATHY[item] for item in sequence) / len(sequence)


def _estimated_charge(sequence: str) -> float:
    return sequence.count("K") + sequence.count("R") + 0.1 * sequence.count("H") - sequence.count("D") - sequence.count("E")


def _local_similarity(query: str, historical: str, operation: dict[str, Any], legal_space: dict[str, Any]) -> float:
    historical_positions = operation_positions(operation)
    if not historical_positions:
        return 1.0
    legal_positions = legal_space.get("legal_positions") or legal_space.get("legal_cysteine_positions") or []
    if operation.get("attachment_site", {}).get("kind") == "LYS_SIDECHAIN":
        legal_positions = [
            item["position"]
            for item in legal_space.get("legal_attachment_sites", [])
            if item.get("kind") == "LYS_SIDECHAIN"
        ]
    if not legal_positions:
        return 0.0
    scores: list[float] = []
    for old_position in historical_positions:
        old_window = historical[max(0, old_position - 3) : min(len(historical), old_position + 2)]
        best = 0.0
        for new_position in legal_positions:
            new_window = query[max(0, new_position - 3) : min(len(query), new_position + 2)]
            alignment = global_alignment(new_window, old_window)
            best = max(best, alignment.identity * alignment.coverage)
        scores.append(best)
    return sum(scores) / len(scores)


class MatchedPairRetriever:
    def __init__(self, store: KnowledgeStore, *, max_examples: int | None = None) -> None:
        self.store = store
        self.config = retrieval_config_snapshot()
        self.max_examples = (
            max_examples if max_examples is not None else self.config["selection"]["max_examples"]
        )
        if not 1 <= self.max_examples <= self.config["selection"]["max_examples"]:
            raise ValueError("max_examples must be within the frozen retrieval selection limit")
        self.schema_validator = LocalSchemaValidator()
        self._cache: dict[str, dict[str, Any]] = {}
        self._cache_lock = threading.Lock()

    def build_bundle(self, query: dict[str, Any]) -> dict[str, Any]:
        self.schema_validator.assert_valid(query, QUERY_SCHEMA)
        if query.get("knowledge_version") not in {None, self.store.knowledge_version}:
            raise ValueError(
                f"KNOWLEDGE_VERSION_NOT_FOUND: requested {query['knowledge_version']}, "
                f"available {self.store.knowledge_version}"
            )
        cache_key = json.dumps(query, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        with self._cache_lock:
            cached = self._cache.get(cache_key)
        if cached is not None:
            return deepcopy(cached)
        bundle = self._build_uncached(query)
        self.schema_validator.assert_valid(bundle, BUNDLE_SCHEMA)
        with self._cache_lock:
            self._cache[cache_key] = deepcopy(bundle)
        return bundle

    def _build_uncached(self, query: dict[str, Any]) -> dict[str, Any]:
        excluded = set(query["exclude_evidence_ids"])
        cards = [item for item in self.store.cards(query["modification_type"]) if item["evidence_id"] not in excluded]
        family_cards = [item for item in cards if item["target_family"].casefold() == query["target_family"].casefold()]
        eligible = family_cards or cards
        scored = [self._score(query, card) for card in eligible]
        selected = self._balanced_selection(scored)
        if not cards:
            status = "NO_MATCHED_EVIDENCE"
        elif not family_cards:
            status = "TARGET_FAMILY_MISMATCH"
        elif selected:
            status = "HIGH_CONFIDENCE_AVAILABLE"
        else:
            status = "NO_HIGH_CONFIDENCE_EVIDENCE"
        quality_counts = Counter(item["evidence_quality"]["pair_quality"] for item in eligible)
        source_counts = Counter(item["provenance"]["source_collection"] for item in eligible)
        limitations = [] if family_cards or not cards else ["NO_EXACT_TARGET_FAMILY_EVIDENCE"]
        specificity = "ASSAY_CONTEXT" if query.get("assay_context") else (
            "SPECIES" if query.get("target_species") else "FAMILY_ONLY"
        )
        bundle = finalize_bundle(
            {
                "knowledge_version": self.store.knowledge_version,
                "retrieval_config_version": RETRIEVAL_CONFIG_VERSION,
                "retrieval_config": self.config,
                "query_summary": {
                    "modification_type": query["modification_type"],
                    "target_family": query["target_family"],
                    "assay_specificity": specificity,
                },
                "coverage": {
                    "status": status,
                    "eligible_evidence_count": len(eligible),
                    "quality_counts": dict(sorted(quality_counts.items())),
                    "source_counts": dict(sorted(source_counts.items())),
                    "limitations": limitations,
                },
                "parent_features": sequence_features(query["parent_sequence"]),
                "modification_prior": self.get_modification_prior(
                    query["modification_type"], query["target_family"]
                ),
                "examples": [item["example"] for item in selected],
            }
        )
        return bundle

    def _score(self, query: dict[str, Any], card: dict[str, Any]) -> dict[str, Any]:
        alignment = global_alignment(query["parent_sequence"], card["parent_sequence"])
        length_proximity = 1.0 - abs(len(query["parent_sequence"]) - len(card["parent_sequence"])) / max(
            len(query["parent_sequence"]), len(card["parent_sequence"])
        )
        charge_proximity = max(0.0, 1.0 - abs(_estimated_charge(query["parent_sequence"]) - _estimated_charge(card["parent_sequence"])) / 10.0)
        hydropathy_proximity = max(0.0, 1.0 - abs(_mean_hydropathy(query["parent_sequence"]) - _mean_hydropathy(card["parent_sequence"])) / 9.0)
        local = _local_similarity(
            query["parent_sequence"],
            card["parent_sequence"],
            card["operation"],
            query["legal_space"],
        )
        target = 1.0 if card["target_family"].casefold() == query["target_family"].casefold() else 0.0
        consistency = card["effect"]["direction_consistency"]
        quality = self.config["evidence_quality_scores"].get(
            card["evidence_quality"]["pair_quality"], 0.0
        )
        assay = self.config["assay_comparability_scores"].get(
            card["evidence_quality"]["assay_comparability"], 0.0
        )
        weights = self.config["score_weights"]
        score = (
            weights["evidence_quality"] * quality
            + weights["assay_comparability"] * assay
            + weights["target_family_match"] * target
            + weights["sequence_similarity"] * alignment.identity * alignment.coverage
            + weights["local_site_similarity"] * local
            + weights["length_proximity"] * length_proximity
            + weights["charge_proximity"] * charge_proximity
            + weights["hydropathy_proximity"] * hydropathy_proximity
            + weights["effect_consistency"] * consistency
        )
        relevance = {
            "retrieval_score": round(score, 6),
            "evidence_quality_score": round(quality, 6),
            "assay_comparability_score": round(assay, 6),
            "target_family_match": bool(target),
            "sequence_identity": round(alignment.identity, 6),
            "paired_coverage": round(alignment.coverage, 6),
            "local_site_similarity": round(local, 6),
            "length_proximity": round(length_proximity, 6),
            "charge_proximity": round(charge_proximity, 6),
            "hydropathy_proximity": round(hydropathy_proximity, 6),
        }
        limitations = list(card["limitations"])
        if not target:
            limitations.append("TARGET_FAMILY_MISMATCH")
        return {
            "score": score,
            "card": card,
            "example": {
                "evidence_id": card["evidence_id"],
                "historical_parent": card["parent_sequence"],
                "historical_operation": card["operation"],
                "target_family": card["target_family"],
                "observed_effect": card["effect"]["label"],
                "evidence_quality": card["evidence_quality"]["pair_quality"],
                "relevance": relevance,
                "limitations": sorted(set(limitations)),
            },
        }

    def _balanced_selection(self, scored: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ordered = sorted(
            scored,
            key=lambda item: (
                -item["score"],
                -self.config["evidence_quality_scores"].get(
                    item["card"]["evidence_quality"]["pair_quality"], 0.0
                ),
                -self.config["assay_comparability_scores"].get(
                    item["card"]["evidence_quality"]["assay_comparability"], 0.0
                ),
                -item["card"]["effect"]["observation_count"],
                -item["card"]["effect"]["direction_consistency"],
                item["card"]["evidence_id"],
            ),
        )
        selected: list[dict[str, Any]] = []
        effect_counts: Counter[str] = Counter()
        source_counts: Counter[str] = Counter()
        for item in ordered:
            label = item["card"]["effect"]["label"]
            reference = item["card"]["provenance"]["source_reference_id"]
            if (
                effect_counts[label] >= self.config["selection"]["max_per_effect"]
                or source_counts[reference]
                >= self.config["selection"]["max_per_source_reference"]
            ):
                continue
            selected.append(item)
            effect_counts[label] += 1
            source_counts[reference] += 1
            if len(selected) == self.max_examples:
                break
        return sorted(selected, key=lambda item: (-item["score"], item["card"]["evidence_id"]))

    def get_modification_prior(self, modification_type: str, target_family: str) -> dict[str, Any]:
        cards = self.store.cards(modification_type)
        family_cards = [
            card for card in cards
            if card["target_family"].casefold() == target_family.casefold()
        ]
        selected = family_cards or cards
        deltas = [card["effect"]["median_delta_log2_mic"] for card in selected]
        counts = Counter(card["effect"]["label"] for card in selected)
        observation_count = sum(card["effect"]["observation_count"] for card in selected)
        return {
            "evidence_count": observation_count,
            "pair_effect_count": len(selected),
            "effect_counts": dict(sorted(counts.items())),
            "quality_counts": dict(sorted(Counter(
                card["evidence_quality"]["pair_quality"] for card in selected
            ).items())),
            "source_counts": dict(sorted(Counter(
                card["provenance"]["source_collection"] for card in selected
            ).items())),
            "evaluation_role_counts": dict(sorted(Counter(
                card["provenance"]["evaluation_role"] for card in selected
            ).items())),
            "median_delta_log2_mic": round(statistics.median(deltas), 6) if deltas else None,
            "mean_direction_consistency": round(
                sum(card["effect"]["direction_consistency"] for card in selected) / len(selected), 6
            ) if selected else None,
            "target_family_match": bool(family_cards),
            "coverage_status": "AVAILABLE" if selected else "NO_MATCHED_EVIDENCE",
        }


class SQLiteEvidenceProvider:
    def __init__(self, database_path: Path, manifest_path: Path | None = None) -> None:
        self.store = KnowledgeStore(database_path, manifest_path)
        self.retriever = MatchedPairRetriever(self.store)

    def build_bundle(self, query: dict[str, Any]) -> dict[str, Any]:
        return self.retriever.build_bundle(query)
