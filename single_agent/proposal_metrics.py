"""Offline metrics for the fixed-slot Agent versus raw-LLM benchmark.

The module deliberately performs no model calls. It reconstructs proposal slots
and unique candidates from the persisted benchmark checkpoints, then applies
deterministic effect, literature-alignment, historical-novelty, and diversity
metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from generation.combiner import normalize_operations, operation_semantic_fingerprint
from generation.modification_events import modification_event_from_operation
from generation.validator import GenerationRuleValidator
from knowledge.features import operation_positions
from knowledge.similarity import global_alignment
from knowledge.store import KnowledgeStore
from single_agent.case_recall import DEFAULT_MANIFEST, load_manifest
from single_agent.proposal_benchmark import _agent_evaluations, _agent_proposals
from single_agent.state import StateStore


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = ROOT / "outputs" / "proposal_comparison_100_strict_slots"
DEFAULT_OUTPUT_ROOT = DEFAULT_INPUT_ROOT / "metrics_8case"
DEFAULT_KNOWLEDGE_DB = ROOT / "artifacts" / "knowledge" / "v1.0.0" / "amp_matched_pairs.sqlite"
CASE_IDS = ("C2", "C3", "C4", "C5", "C6", "C8", "C9", "C10")
DEFAULT_METHODS = ("agent", "raw_llm")
SLOT_COUNT = 100
TOP_K = (5, 10, 20)
MATCHED_PORTFOLIO_K = 20
EXACT_RECALL_INCOMPARABLE_CASES = frozenset({"C9"})
PARAMETER_KEYS = (
    "lipid_id",
    "staple_id",
    "residue_id",
    "peg_id",
    "template_id",
    "scaffold_id",
    "linker_id",
)


class ProposalMetricsError(RuntimeError):
    """Raised when persisted benchmark data cannot be analyzed safely."""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProposalMetricsError(f"cannot read JSON {path}: {exc}") from exc


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    return None


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def _median(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.median(values) if values else None


def _f1(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    overlap = len(left & right)
    precision = overlap / len(left)
    recall = overlap / len(right)
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def _recall(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(right) if right else 0.0


def _canonical_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _event_metadata(operation: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return modification_event_from_operation(dict(operation))
    except (KeyError, TypeError, ValueError):
        operation_type = str(operation.get("type", "UNKNOWN"))
        return {
            "normalized_name": operation_type,
            "macro_category": "UNKNOWN_OR_UNRESOLVED",
            "position_scope": "UNKNOWN",
        }


class OperationGroup:
    """Aggregated operation features used by alignment and novelty metrics."""

    def __init__(
        self,
        normalized: str,
        macro: str,
        types: set[str],
        positions: set[int],
        scopes: set[str],
        parameters: set[str],
    ) -> None:
        self.normalized = normalized
        self.macro = macro
        self.types = types
        self.positions = positions
        self.scopes = scopes
        self.parameters = parameters


def _operation_groups(operations: Sequence[Mapping[str, Any]]) -> list[OperationGroup]:
    grouped: dict[str, OperationGroup] = {}
    for operation in operations:
        raw = dict(operation)
        metadata = _event_metadata(raw)
        normalized = str(metadata.get("normalized_name") or raw.get("type") or "UNKNOWN")
        group = grouped.get(normalized)
        if group is None:
            group = OperationGroup(
                normalized=normalized,
                macro=str(metadata.get("macro_category") or "UNKNOWN_OR_UNRESOLVED"),
                types=set(),
                positions=set(),
                scopes=set(),
                parameters=set(),
            )
            grouped[normalized] = group
        operation_type = raw.get("type")
        if operation_type is not None:
            group.types.add(str(operation_type))
        group.positions.update(int(item) for item in operation_positions(raw))
        scope = metadata.get("position_scope")
        if scope is not None:
            group.scopes.add(str(scope))
        attachment = raw.get("attachment_site")
        if isinstance(attachment, Mapping) and attachment.get("kind") is not None:
            group.scopes.add(f"ATTACHMENT:{attachment['kind']}")
        for key in PARAMETER_KEYS:
            if key in raw:
                group.parameters.add(f"{key}={_canonical_value(raw[key])}")
    return sorted(grouped.values(), key=lambda item: item.normalized)


def _site_similarity(candidate: OperationGroup, target: OperationGroup) -> float:
    if candidate.positions and target.positions:
        union = candidate.positions | target.positions
        return len(candidate.positions & target.positions) / len(union) if union else 0.0
    if not candidate.positions and not target.positions:
        return 1.0 if candidate.scopes & target.scopes else 0.0
    return 0.0


def _parameter_similarity(candidate: OperationGroup, target: OperationGroup) -> float:
    if not target.parameters:
        return 1.0 if not candidate.parameters else 0.5
    return len(candidate.parameters & target.parameters) / len(target.parameters)


def operation_alignment(
    candidate_operations: Sequence[Mapping[str, Any]],
    target_operations: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Return graded mechanism/site/parameter similarity to a target operation set."""

    candidate_groups = _operation_groups(candidate_operations)
    target_groups = _operation_groups(target_operations)
    candidate_types = {item for group in candidate_groups for item in group.types}
    target_types = {item for group in target_groups for item in group.types}
    candidate_normalized = {group.normalized for group in candidate_groups}
    target_normalized = {group.normalized for group in target_groups}
    candidate_macros = {group.macro for group in candidate_groups}
    target_macros = {group.macro for group in target_groups}

    type_recall = _recall(candidate_types, target_types)
    normalized_recall = _recall(candidate_normalized, target_normalized)
    macro_recall = _recall(candidate_macros, target_macros)
    type_f1 = _f1(candidate_types, target_types)
    normalized_f1 = _f1(candidate_normalized, target_normalized)
    macro_f1 = _f1(candidate_macros, target_macros)
    mechanism = 0.5 * normalized_f1 + 0.3 * type_f1 + 0.2 * macro_f1

    site_values: list[tuple[float, int]] = []
    parameter_values: list[tuple[float, int]] = []
    for target in target_groups:
        same_normalized = [item for item in candidate_groups if item.normalized == target.normalized]
        same_macro = [item for item in candidate_groups if item.macro == target.macro]
        matches = same_normalized or same_macro
        if not matches:
            site_values.append((0.0, max(1, len(target.positions))))
            parameter_values.append((0.0, 1))
            continue
        weight = max(1, len(target.positions))
        best_site = max(_site_similarity(item, target) for item in matches)
        best_parameter = max(_parameter_similarity(item, target) for item in matches)
        if not same_normalized:
            best_site *= 0.5
            best_parameter *= 0.5
        site_values.append((best_site, weight))
        parameter_values.append((best_parameter, 1))

    site_score = (
        sum(value * weight for value, weight in site_values) / sum(weight for _, weight in site_values)
        if site_values
        else 0.0
    )
    parameter_score = (
        sum(value * weight for value, weight in parameter_values) / sum(weight for _, weight in parameter_values)
        if parameter_values
        else 0.0
    )
    return {
        "type_recall": type_recall,
        "normalized_recall": normalized_recall,
        "macro_recall": macro_recall,
        "mechanism_score": mechanism,
        "site_score": site_score,
        "parameter_score": parameter_score,
        "graded_similarity": 0.5 * mechanism + 0.3 * site_score + 0.2 * parameter_score,
    }


def _operation_tokens(operations: Sequence[Mapping[str, Any]]) -> set[str]:
    tokens: set[str] = set()
    for operation in operations:
        raw = dict(operation)
        metadata = _event_metadata(raw)
        tokens.add(f"type:{raw.get('type', 'UNKNOWN')}")
        tokens.add(f"normalized:{metadata.get('normalized_name', raw.get('type', 'UNKNOWN'))}")
        tokens.add(f"macro:{metadata.get('macro_category', 'UNKNOWN')}")
        tokens.add(f"scope:{metadata.get('position_scope', 'UNKNOWN')}")
        for position in operation_positions(raw):
            tokens.add(f"position:{position}")
        for key in PARAMETER_KEYS:
            if key in raw:
                tokens.add(f"{key}:{_canonical_value(raw[key])}")
    return tokens


def _jaccard_distance(left: set[str], right: set[str]) -> float:
    union = left | right
    return 1.0 - (len(left & right) / len(union) if union else 1.0)


def diversity_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize operation-space coverage without rewarding invalid proposals."""

    if not rows:
        return {
            "candidate_count": 0,
            "operation_type_count": 0,
            "operation_type_entropy": 0.0,
            "normalized_operation_type_entropy": 0.0,
            "effective_operation_type_count": 0.0,
            "macro_category_coverage": 0,
            "mean_pairwise_event_distance": None,
        }
    labels: list[str] = []
    macros: set[str] = set()
    token_sets: list[set[str]] = []
    for row in rows:
        operations = row.get("operations") or []
        groups = _operation_groups(operations)
        labels.extend(group.normalized for group in groups)
        macros.update(group.macro for group in groups)
        token_sets.append(_operation_tokens(operations))
    counts = Counter(labels)
    total = sum(counts.values())
    probabilities = [count / total for count in counts.values()]
    entropy = -sum(probability * math.log(probability) for probability in probabilities)
    distances = [
        _jaccard_distance(left, right)
        for index, left in enumerate(token_sets)
        for right in token_sets[index + 1 :]
    ]
    return {
        "candidate_count": len(rows),
        "operation_type_count": len(counts),
        "operation_type_entropy": entropy,
        "normalized_operation_type_entropy": (
            entropy / math.log(len(counts)) if len(counts) > 1 else 0.0
        ),
        "effective_operation_type_count": math.exp(entropy),
        "macro_category_coverage": len(macros),
        "mean_pairwise_event_distance": _mean(distances),
    }


def _historical_similarity(
    candidate: Mapping[str, Any], reference: Mapping[str, Any]
) -> float:
    alignment = global_alignment(
        str(candidate["parent_sequence"]), str(reference["parent_sequence"])
    )
    sequence_similarity = alignment.identity * alignment.coverage
    operation_similarity = operation_alignment(
        candidate.get("operations", []), reference.get("operations", [])
    )["graded_similarity"]
    return 0.5 * sequence_similarity + 0.5 * operation_similarity


def load_historical_references(database_path: Path) -> list[dict[str, Any]]:
    """Load runtime-eligible cards from the frozen knowledge artifact."""

    store = KnowledgeStore(database_path)
    validator = GenerationRuleValidator()
    references: list[dict[str, Any]] = []
    for modification_type in validator.modification_types:
        for card in store.cards(modification_type):
            operation = card.get("operation")
            parent_sequence = card.get("parent_sequence")
            if not isinstance(operation, Mapping) or not isinstance(parent_sequence, str):
                continue
            references.append(
                {
                    "evidence_id": card.get("evidence_id"),
                    "parent_sequence": parent_sequence,
                    "operations": [dict(operation)],
                    "source_reference_id": card.get("provenance", {}).get("source_reference_id"),
                }
            )
    return references


def add_historical_novelty(
    rows: Sequence[dict[str, Any]], references: Sequence[Mapping[str, Any]]
) -> None:
    sequence_cache: dict[tuple[str, str], float] = {}
    for row in rows:
        if not references:
            row.update(
                {
                    "nearest_reference_similarity": None,
                    "historical_novelty": None,
                    "nearest_reference_id": None,
                }
            )
            continue
        best_similarity = -1.0
        best_reference: Mapping[str, Any] | None = None
        for reference in references:
            cache_key = (str(row["parent_sequence"]), str(reference["parent_sequence"]))
            sequence_similarity = sequence_cache.get(cache_key)
            if sequence_similarity is None:
                alignment = global_alignment(*cache_key)
                sequence_similarity = alignment.identity * alignment.coverage
                sequence_cache[cache_key] = sequence_similarity
            operation_similarity = operation_alignment(
                row.get("operations", []), reference.get("operations", [])
            )["graded_similarity"]
            similarity = 0.5 * sequence_similarity + 0.5 * operation_similarity
            if similarity > best_similarity:
                best_similarity = similarity
                best_reference = reference
        row.update(
            {
                "nearest_reference_similarity": best_similarity,
                "historical_novelty": 1.0 - best_similarity,
                "nearest_reference_id": (
                    best_reference.get("evidence_id") if best_reference is not None else None
                ),
            }
        )


def _target_info(case: Mapping[str, Any], validator: GenerationRuleValidator) -> dict[str, Any]:
    expected = normalize_operations(
        validator,
        str(case["parent_sequence"]),
        [dict(item) for item in case["expected_operations"]],
        min_operations=1,
        max_operations=max(1, len(case["expected_operations"])),
    )
    return {
        "case_id": case["case_id"],
        "parent_name": case.get("parent_name"),
        "parent_sequence": case["parent_sequence"],
        "literature_effect_direction": case.get("literature_effect_direction"),
        "expected_operations": expected,
        "target_signature": operation_semantic_fingerprint(expected),
    }


def _load_method_records(
    input_root: Path, case_id: str, method: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    directory = input_root / "cases" / case_id / method
    result = _read_json(directory / "result.json")
    if not isinstance(result, Mapping) or result.get("status") != "COMPLETED":
        raise ProposalMetricsError(f"incomplete {case_id}/{method} result")
    proposals = result.get("proposals")
    evaluation_path = directory / "evaluations.json"
    if evaluation_path.is_file():
        evaluations_store = _read_json(evaluation_path)
        evaluations = (
            evaluations_store.get("evaluations")
            if isinstance(evaluations_store, Mapping)
            else None
        )
    elif method == "agent":
        state = StateStore.load(directory / "state.json")
        evaluations = _agent_evaluations(state.candidates.candidates)
    else:
        evaluations = None
    if not isinstance(proposals, list) or not isinstance(evaluations, Mapping):
        raise ProposalMetricsError(f"invalid persisted records for {case_id}/{method}")
    if len(proposals) != SLOT_COUNT:
        raise ProposalMetricsError(
            f"{case_id}/{method} has {len(proposals)} slots"
        )

    slots: list[dict[str, Any]] = []
    unique: dict[str, dict[str, Any]] = {}
    for proposal in proposals:
        if not isinstance(proposal, Mapping):
            raise ProposalMetricsError(f"invalid proposal record in {case_id}/{method}")
        candidate_id = proposal.get("candidate_id")
        evaluation = evaluations.get(str(candidate_id), {}) if candidate_id is not None else {}
        if not isinstance(evaluation, Mapping):
            evaluation = {}
        scores = evaluation.get("secondary_scores")
        scores = scores if isinstance(scores, Mapping) else {}
        direction = str(evaluation.get("effect_direction") or "").lower() or None
        operations = proposal.get("normalized_operations")
        if not isinstance(operations, list):
            operations = None
        slot = {
            "case_id": case_id,
            "method": method,
            "proposal_index": proposal.get("proposal_index"),
            "status": proposal.get("status"),
            "candidate_id": candidate_id,
            "operations": operations,
            "effect_direction": direction,
            "p_improve": _safe_float(scores.get("pair_improve_probability")),
            "p_neutral": _safe_float(scores.get("pair_neutral_probability")),
            "p_worsen": _safe_float(scores.get("pair_worsen_probability")),
            "objective_delta": _safe_float(evaluation.get("objective_delta")),
            "uncertainty": _safe_float(evaluation.get("uncertainty")),
        }
        slots.append(slot)
        if proposal.get("status") == "VALID_UNIQUE" and candidate_id is not None:
            if operations is None:
                raise ProposalMetricsError(f"unique candidate {candidate_id} has no operations")
            unique[str(candidate_id)] = dict(slot)
    return slots, list(unique.values()), dict(result.get("resource_usage") or {})


def _top_k(rows: Sequence[Mapping[str, Any]], k: int) -> list[Mapping[str, Any]]:
    def sort_delta(row: Mapping[str, Any]) -> float:
        value = _safe_float(row.get("objective_delta"))
        return value if value is not None else float("-inf")

    return sorted(
        rows,
        key=lambda row: (
            -sort_delta(row),
            str(row.get("candidate_id")),
        ),
    )[:k]


def _is_ni(row: Mapping[str, Any]) -> bool:
    return row.get("effect_direction") in {"improve", "neutral"}


def _novelty_value(row: Mapping[str, Any]) -> float:
    """Return a bounded novelty contribution; missing novelty is not rewarded."""

    value = _safe_float(row.get("historical_novelty"))
    return min(1.0, max(0.0, value)) if value is not None else 0.0


def novelty_slot_utilities(
    candidates: Sequence[Mapping[str, Any]], slot_count: int = SLOT_COUNT
) -> dict[str, float]:
    """Compute novelty utilities with invalid, duplicate, and unfilled slots as zero.

    ``candidates`` contains unique-valid records only. Dividing by the fixed
    proposal-slot denominator therefore assigns zero contribution to every
    record absent from this collection.
    """

    if slot_count < 1:
        raise ValueError("slot_count must be positive")
    valid_novelty = sum(_novelty_value(item) for item in candidates) / slot_count
    ni_novelty = sum(_novelty_value(item) for item in candidates if _is_ni(item)) / slot_count
    half_neutral_novelty = sum(
        _novelty_value(item)
        * (
            float(item.get("p_improve") or 0.0)
            + 0.5 * float(item.get("p_neutral") or 0.0)
        )
        for item in candidates
    ) / slot_count
    return {
        "valid_slot_utility": valid_novelty,
        "ni_slot_utility": ni_novelty,
        "half_neutral_slot_utility": half_neutral_novelty,
    }


def _matched_portfolio_profiles(
    case_id: str,
    candidates_by_method: Mapping[str, Sequence[Mapping[str, Any]]],
    methods: Sequence[str] = DEFAULT_METHODS,
    requested_k: int = MATCHED_PORTFOLIO_K,
) -> list[dict[str, Any]]:
    """Compare equally sized, score-ranked valid portfolios across methods."""

    if requested_k < 1:
        raise ValueError("requested_k must be positive")
    missing = [method for method in methods if method not in candidates_by_method]
    if missing:
        raise ProposalMetricsError(f"{case_id} has no candidates for methods: {missing}")
    effective_k = min(
        requested_k,
        *(len(candidates_by_method[method]) for method in methods),
    )
    profiles: list[dict[str, Any]] = []
    for method in methods:
        available = candidates_by_method[method]
        selected = _top_k(available, effective_k)
        diversity = diversity_metrics(selected)
        profiles.append(
            {
                "case_id": case_id,
                "method": method,
                "requested_k": requested_k,
                "effective_k": effective_k,
                "available_unique_count": len(available),
                "selection_rule": "objective_delta_descending_then_candidate_id",
                "ni_rate": sum(_is_ni(item) for item in selected) / effective_k if effective_k else None,
                "strict_improve_rate": (
                    sum(item.get("effect_direction") == "improve" for item in selected) / effective_k
                    if effective_k
                    else None
                ),
                "soft_half_mean": (
                    sum(
                        float(item.get("p_improve") or 0.0)
                        + 0.5 * float(item.get("p_neutral") or 0.0)
                        for item in selected
                    )
                    / effective_k
                    if effective_k
                    else None
                ),
                "mean_historical_novelty": _mean(_novelty_value(item) for item in selected),
                "mean_graded_literature_similarity": _mean(
                    float(item["graded_similarity"]) for item in selected
                ),
                "exact_target_recall": (
                    any(bool(item.get("exact_target")) for item in selected)
                    if case_id not in EXACT_RECALL_INCOMPARABLE_CASES
                    else None
                ),
                "diversity": diversity,
            }
        )
    return profiles


def _case_summary(
    target: Mapping[str, Any],
    method: str,
    slots: Sequence[Mapping[str, Any]],
    candidates: Sequence[dict[str, Any]],
    resource_usage: Mapping[str, Any],
    novelty_threshold: float | None,
) -> dict[str, Any]:
    statuses = Counter(str(item.get("status")) for item in slots)
    directions = Counter(str(item.get("effect_direction")) for item in candidates)
    ni = [item for item in candidates if _is_ni(item)]
    strict = [item for item in candidates if item.get("effect_direction") == "improve"]
    soft_ni = [
        float(item.get("p_improve") or 0.0) + float(item.get("p_neutral") or 0.0)
        for item in candidates
    ]
    soft_half = [
        float(item.get("p_improve") or 0.0) + 0.5 * float(item.get("p_neutral") or 0.0)
        for item in candidates
    ]
    signed = [
        float(item.get("p_improve") or 0.0) - float(item.get("p_worsen") or 0.0)
        for item in candidates
    ]
    top_k_metrics: dict[str, Any] = {}
    for k in TOP_K:
        selected = _top_k(candidates, k)
        top_k_metrics[str(k)] = {
            "available": len(selected),
            "ni_rate_padded": sum(
                item.get("effect_direction") in {"improve", "neutral"} for item in selected
            ) / k,
            "strict_improve_rate_padded": sum(
                item.get("effect_direction") == "improve" for item in selected
            ) / k,
            "soft_ni_padded": sum(
                float(item.get("p_improve") or 0.0) + float(item.get("p_neutral") or 0.0)
                for item in selected
            ) / k,
            "mean_graded_literature_similarity": _mean(
                float(item["graded_similarity"]) for item in selected
            ),
        }
    neutral_rows = [item for item in candidates if item.get("effect_direction") == "neutral"]
    improve_rows = [item for item in candidates if item.get("effect_direction") == "improve"]
    novel_ni = [
        item
        for item in ni
        if novelty_threshold is not None
        and item.get("historical_novelty") is not None
        and float(item["historical_novelty"]) >= novelty_threshold
    ]
    diversity_all = diversity_metrics(candidates)
    diversity_ni = diversity_metrics(ni)
    novelty_utilities = novelty_slot_utilities(candidates, slot_count=len(slots))
    tokens = resource_usage.get("tokens") if isinstance(resource_usage.get("tokens"), Mapping) else {}
    total_tokens = _safe_float(tokens.get("total_tokens"))
    model_calls = int(resource_usage.get("model_call_count") or 0)
    tool_calls = int(resource_usage.get("tool_call_count") or 0)
    exact_target = any(bool(item.get("exact_target")) for item in candidates)
    return {
        "case_id": target["case_id"],
        "method": method,
        "literature_effect_direction": target.get("literature_effect_direction"),
        "slot_count": len(slots),
        "unique_valid_count": len(candidates),
        "ni_count": len(ni),
        "strict_improve_count": len(strict),
        "direction_counts": dict(sorted(directions.items())),
        "status_counts": dict(sorted(statuses.items())),
        "ni_slot_yield": len(ni) / SLOT_COUNT,
        "strict_improve_slot_yield": len(strict) / SLOT_COUNT,
        "unique_valid_yield": len(candidates) / SLOT_COUNT,
        "ni_conditional_rate": len(ni) / len(candidates) if candidates else None,
        "soft_ni_slot_mean": sum(soft_ni) / SLOT_COUNT,
        "soft_half_slot_mean": sum(soft_half) / SLOT_COUNT,
        "signed_direction_slot_mean": sum(signed) / SLOT_COUNT,
        "objective_delta_mean": _mean(
            float(item["objective_delta"])
            for item in candidates
            if item.get("objective_delta") is not None
        ),
        "objective_delta_best": max(
            (float(item["objective_delta"]) for item in candidates if item.get("objective_delta") is not None),
            default=None,
        ),
        "neutral_analysis": {
            "neutral_count": len(neutral_rows),
            "improve_count": len(improve_rows),
            "neutral_mean_p_improve": _mean(float(item["p_improve"]) for item in neutral_rows),
            "neutral_mean_p_neutral": _mean(float(item["p_neutral"]) for item in neutral_rows),
            "neutral_mean_p_worsen": _mean(float(item["p_worsen"]) for item in neutral_rows),
            "neutral_mean_p_neutral_minus_p_improve": _mean(
                float(item["p_neutral"]) - float(item["p_improve"]) for item in neutral_rows
            ),
            "neutral_mean_objective_delta": _mean(
                float(item["objective_delta"])
                for item in neutral_rows
                if item.get("objective_delta") is not None
            ),
            "improve_mean_p_improve": _mean(float(item["p_improve"]) for item in improve_rows),
            "improve_mean_p_neutral": _mean(float(item["p_neutral"]) for item in improve_rows),
            "improve_mean_p_improve_minus_p_neutral": _mean(
                float(item["p_improve"]) - float(item["p_neutral"]) for item in improve_rows
            ),
        },
        "literature_alignment": {
            "exact_target_found": exact_target,
            "best_mechanism_score": max((float(item["mechanism_score"]) for item in candidates), default=None),
            "best_site_score": max((float(item["site_score"]) for item in candidates), default=None),
            "best_parameter_score": max((float(item["parameter_score"]) for item in candidates), default=None),
            "best_graded_similarity": max(
                (float(item["graded_similarity"]) for item in candidates), default=None
            ),
            "mean_top10_graded_similarity": _mean(
                float(item["graded_similarity"]) for item in _top_k(candidates, 10)
            ),
        },
        "historical_novelty": {
            "mean": _mean(
                float(item["historical_novelty"])
                for item in candidates
                if item.get("historical_novelty") is not None
            ),
            "median": _median(
                float(item["historical_novelty"])
                for item in candidates
                if item.get("historical_novelty") is not None
            ),
            "mean_ni": _mean(
                float(item["historical_novelty"])
                for item in ni
                if item.get("historical_novelty") is not None
            ),
            "novelty_threshold": novelty_threshold,
            "novel_ni_count": len(novel_ni),
            "novel_ni_slot_yield": len(novel_ni) / SLOT_COUNT,
            **novelty_utilities,
        },
        "diversity": {"all": diversity_all, "ni": diversity_ni},
        "top_k": top_k_metrics,
        "resource_usage": {
            "model_call_count": model_calls,
            "tool_call_count": tool_calls,
            "total_tokens": int(total_tokens) if total_tokens is not None else None,
            "ni_per_model_call": len(ni) / model_calls if model_calls else None,
            "ni_per_1000_tokens": len(ni) / (total_tokens / 1000.0) if total_tokens else None,
        },
    }


def _quantile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _aggregate_method(case_summaries: Sequence[Mapping[str, Any]], method: str) -> dict[str, Any]:
    selected = [item for item in case_summaries if item["method"] == method]
    total_slots = sum(int(item["slot_count"]) for item in selected)
    fields = (
        "ni_slot_yield",
        "strict_improve_slot_yield",
        "unique_valid_yield",
        "ni_conditional_rate",
        "soft_ni_slot_mean",
        "soft_half_slot_mean",
        "signed_direction_slot_mean",
        "objective_delta_mean",
    )
    macro = {
        field: _mean(
            float(item[field]) for item in selected if item.get(field) is not None
        )
        for field in fields
    }
    neutral_count = sum(int(item["neutral_analysis"]["neutral_count"]) for item in selected)
    def weighted_neutral(field: str) -> float | None:
        values = [
            (
                int(item["neutral_analysis"]["neutral_count"]),
                item["neutral_analysis"].get(field),
            )
            for item in selected
            if item["neutral_analysis"].get(field) is not None
        ]
        denominator = sum(count for count, _ in values)
        return (
            sum(count * float(value) for count, value in values) / denominator
            if denominator
            else None
        )
    return {
        "method": method,
        "completed_case_count": len(selected),
        "slot_count": total_slots,
        "unique_valid_count": sum(int(item["unique_valid_count"]) for item in selected),
        "ni_count": sum(int(item["ni_count"]) for item in selected),
        "strict_improve_count": sum(int(item["strict_improve_count"]) for item in selected),
        "ni_slot_yield": (
            sum(int(item["ni_count"]) for item in selected) / total_slots if total_slots else 0.0
        ),
        "strict_improve_slot_yield": (
            sum(int(item["strict_improve_count"]) for item in selected) / total_slots
            if total_slots
            else 0.0
        ),
        "unique_valid_yield": (
            sum(int(item["unique_valid_count"]) for item in selected) / total_slots
            if total_slots
            else 0.0
        ),
        "macro_average": macro,
        "neutral_analysis": {
            "neutral_count": neutral_count,
            "mean_p_improve": weighted_neutral("neutral_mean_p_improve"),
            "mean_p_neutral": weighted_neutral("neutral_mean_p_neutral"),
            "mean_p_worsen": weighted_neutral("neutral_mean_p_worsen"),
            "mean_p_neutral_minus_p_improve": weighted_neutral(
                "neutral_mean_p_neutral_minus_p_improve"
            ),
            "mean_objective_delta": weighted_neutral("neutral_mean_objective_delta"),
        },
        "mean_best_graded_similarity": _mean(
            float(item["literature_alignment"]["best_graded_similarity"])
            for item in selected
            if item["literature_alignment"].get("best_graded_similarity") is not None
        ),
        "mean_historical_novelty": _mean(
            float(item["historical_novelty"]["mean"]) for item in selected if item["historical_novelty"].get("mean") is not None
        ),
        "mean_novel_ni_slot_yield": _mean(
            float(item["historical_novelty"]["novel_ni_slot_yield"]) for item in selected
        ),
        "mean_valid_novelty_slot_utility": _mean(
            float(item["historical_novelty"]["valid_slot_utility"]) for item in selected
        ),
        "mean_ni_novelty_slot_utility": _mean(
            float(item["historical_novelty"]["ni_slot_utility"]) for item in selected
        ),
        "mean_half_neutral_novelty_slot_utility": _mean(
            float(item["historical_novelty"]["half_neutral_slot_utility"])
            for item in selected
        ),
        "model_call_count": sum(int(item["resource_usage"]["model_call_count"]) for item in selected),
        "tool_call_count": sum(int(item["resource_usage"]["tool_call_count"]) for item in selected),
        "total_tokens": sum(
            int(item["resource_usage"]["total_tokens"])
            for item in selected
            if item["resource_usage"].get("total_tokens") is not None
        ),
    }


def _aggregate_matched_portfolios(
    profiles: Sequence[Mapping[str, Any]], method: str
) -> dict[str, Any]:
    selected = [item for item in profiles if item["method"] == method]
    fields = (
        "effective_k",
        "ni_rate",
        "strict_improve_rate",
        "soft_half_mean",
        "mean_historical_novelty",
        "mean_graded_literature_similarity",
    )
    exact_recall_values = [
        float(bool(item["exact_target_recall"]))
        for item in selected
        if item.get("exact_target_recall") is not None
    ]
    return {
        "method": method,
        "case_count": len(selected),
        "requested_k": MATCHED_PORTFOLIO_K,
        "cases_below_requested_k": sum(
            int(item["effective_k"]) < int(item["requested_k"]) for item in selected
        ),
        "macro_average": {
            field: _mean(float(item[field]) for item in selected if item.get(field) is not None)
            for field in fields
        },
        "exact_target_recall_case_count": len(exact_recall_values),
        "exact_target_recall_rate": _mean(exact_recall_values),
        "mean_operation_type_count": _mean(
            float(item["diversity"]["operation_type_count"]) for item in selected
        ),
        "mean_effective_operation_type_count": _mean(
            float(item["diversity"]["effective_operation_type_count"]) for item in selected
        ),
        "mean_macro_category_coverage": _mean(
            float(item["diversity"]["macro_category_coverage"]) for item in selected
        ),
        "mean_pairwise_event_distance": _mean(
            float(item["diversity"]["mean_pairwise_event_distance"])
            for item in selected
            if item["diversity"].get("mean_pairwise_event_distance") is not None
        ),
    }


def _clean_candidate_row(row: Mapping[str, Any]) -> dict[str, Any]:
    cleaned = dict(row)
    cleaned["operations_json"] = json.dumps(row.get("operations") or [], ensure_ascii=False, sort_keys=True)
    cleaned.pop("operations", None)
    return cleaned


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(fields),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _pct(value: Any) -> str:
    return "-" if value is None else f"{100.0 * float(value):.1f}%"


def _num(value: Any) -> str:
    return "-" if value is None else f"{float(value):.3f}"


def _markdown_report(
    summary: Mapping[str, Any],
    case_summaries: Sequence[Mapping[str, Any]],
    references: int,
    methods: Sequence[str],
) -> str:
    lines = [
        "# Offline 8-Case Proposal Metrics",
        "",
        "This report is a single-run, post-hoc reanalysis of the persisted fixed-100-slot benchmark. It makes no model calls.",
        "",
        f"Cases: `{', '.join(summary['cases'])}`. Historical reference cards: `{references}`.",
        "",
        "## Main portfolio result",
        "",
        "| Method | NI candidates | NI slot yield | Strict improve | Unique-valid yield | Soft NI | Soft half-neutral | Novel-NI utility | Novel half-neutral utility | Thresholded novel+NI yield | Model calls | Tool calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        item = summary["methods"][method]
        macro = item["macro_average"]
        lines.append(
            "| {method} | {ni} | {ni_yield} | {strict} | {valid} | {soft} | {half} | {novel_ni} | {novel_half} | {thresholded_novel} | {models} | {tools} |".format(
                method=method,
                ni=item["ni_count"],
                ni_yield=_pct(item["ni_slot_yield"]),
                strict=_pct(item["strict_improve_slot_yield"]),
                valid=_pct(item["unique_valid_yield"]),
                soft=_num(macro.get("soft_ni_slot_mean")),
                half=_num(macro.get("soft_half_slot_mean")),
                novel_ni=_num(item.get("mean_ni_novelty_slot_utility")),
                novel_half=_num(item.get("mean_half_neutral_novelty_slot_utility")),
                thresholded_novel=_pct(item.get("mean_novel_ni_slot_yield")),
                models=item["model_call_count"],
                tools=item["tool_call_count"],
            )
        )
    lines.extend(
        [
            "",
            "The primary NI endpoint counts improve and neutral as non-worsening, while invalid, duplicate, and unfilled slots remain in the fixed denominator. Novel-NI utility is the sum of historical novelty over unique-valid NI candidates divided by the same 100-slot denominator; it therefore assigns zero to every failed slot.",
            "",
            "## Case-level portfolio metrics",
            "",
            "| Case | Method | Valid | NI | NI yield | Strict improve | Soft NI | Best literature similarity | Novelty | Operation types |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in case_summaries:
        lines.append(
            "| {case} | {method} | {valid} | {ni} | {ni_yield} | {strict} | {soft} | {lit} | {novelty} | {types} |".format(
                case=item["case_id"],
                method=item["method"],
                valid=item["unique_valid_count"],
                ni=item["ni_count"],
                ni_yield=_pct(item["ni_slot_yield"]),
                strict=_pct(item["strict_improve_slot_yield"]),
                soft=_num(item["soft_ni_slot_mean"]),
                lit=_num(item["literature_alignment"].get("best_graded_similarity")),
                novelty=_num(item["historical_novelty"].get("mean")),
                types=item["diversity"]["all"]["operation_type_count"],
            )
        )
    matched = summary["matched_portfolios"]
    exact_recall_case_count = matched["methods"][methods[0]]["exact_target_recall_case_count"]
    lines.extend(
        [
            "",
            f"## Matched valid-portfolio profile (top-{matched['requested_k']})",
            "",
            "Each case takes the same number of unique-valid candidates from every compared method: `min(requested K, valid counts across methods)`. Candidates are ordered by the shared frozen `objective_delta` score, then candidate ID. This profile is conditional on delivery and must be read together with the fixed-slot table above.",
            "",
            f"| Method | Mean effective K | Cases below K | NI rate@K | Strict improve@K | Historical novelty@K | Literature alignment@K | Exact recall@K (n={exact_recall_case_count}) | Effective operation types@K | Event Jaccard distance@K |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method in methods:
        item = matched["methods"][method]
        macro = item["macro_average"]
        lines.append(
            "| {method} | {k} | {below} | {ni} | {strict} | {novelty} | {literature} | {recall} | {types} | {distance} |".format(
                method=method,
                k=_num(macro.get("effective_k")),
                below=item["cases_below_requested_k"],
                ni=_pct(macro.get("ni_rate")),
                strict=_pct(macro.get("strict_improve_rate")),
                novelty=_num(macro.get("mean_historical_novelty")),
                literature=_num(macro.get("mean_graded_literature_similarity")),
                recall=_pct(item.get("exact_target_recall_rate")),
                types=_num(item.get("mean_effective_operation_type_count")),
                distance=_num(item.get("mean_pairwise_event_distance")),
            )
        )
    lines.extend(
        [
            "",
            "## Pooled neutral analysis",
            "",
            "| Method | Neutral candidates | Mean p(I) | Mean p(N) | Mean p(W) | Mean N-I gap | Mean objective delta |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method in methods:
        neutral = summary["methods"][method]["neutral_analysis"]
        lines.append(
            "| {method} | {count} | {pi} | {pn} | {pw} | {gap} | {delta} |".format(
                method=method,
                count=neutral["neutral_count"],
                pi=_num(neutral.get("mean_p_improve")),
                pn=_num(neutral.get("mean_p_neutral")),
                pw=_num(neutral.get("mean_p_worsen")),
                gap=_num(neutral.get("mean_p_neutral_minus_p_improve")),
                delta=_num(neutral.get("mean_objective_delta")),
            )
        )
    lines.extend(
        [
            "",
            "## Neutral versus improve",
            "",
            "| Case | Method | Neutral count | Neutral mean p(I) | Neutral mean p(N) | Neutral N-I gap | Improve mean p(I) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in case_summaries:
        neutral = item["neutral_analysis"]
        lines.append(
            "| {case} | {method} | {count} | {pi} | {pn} | {gap} | {ipi} |".format(
                case=item["case_id"],
                method=item["method"],
                count=neutral["neutral_count"],
                pi=_num(neutral.get("neutral_mean_p_improve")),
                pn=_num(neutral.get("neutral_mean_p_neutral")),
                gap=_num(neutral.get("neutral_mean_p_neutral_minus_p_improve")),
                ipi=_num(neutral.get("improve_mean_p_improve")),
            )
        )
    lines.extend(
        [
            "",
            "## Full-pool literature diagnostic",
            "",
            "| Case | Method | Exact target found | Mechanism | Site | Parameter | Best graded | Top-10 graded |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in case_summaries:
        alignment = item["literature_alignment"]
        lines.append(
            "| {case} | {method} | {exact} | {mechanism} | {site} | {parameter} | {graded} | {top10} |".format(
                case=item["case_id"],
                method=item["method"],
                exact="yes" if alignment["exact_target_found"] else "no",
                mechanism=_num(alignment.get("best_mechanism_score")),
                site=_num(alignment.get("best_site_score")),
                parameter=_num(alignment.get("best_parameter_score")),
                graded=_num(alignment.get("best_graded_similarity")),
                top10=_num(alignment.get("mean_top10_graded_similarity")),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation and protocol",
            "",
            "- `NI slot yield` is the primary portfolio endpoint; strict improve and soft probabilities are secondary direction-quality measures.",
            "- Historical novelty is one minus nearest-neighbor similarity to runtime-eligible knowledge cards. The continuous Novel-NI and novel half-neutral utilities use all fixed slots; the thresholded novel+NI yield is retained only as a sensitivity analysis at the pooled novelty quantile recorded in `summary.json`.",
            "- The matched top-K profile standardizes the number of unique-valid candidates before comparing novelty, diversity, and literature alignment. It is a conditional portfolio description, not a replacement for fixed-slot candidate delivery.",
            "- C9 literature alignment uses operation groups and atomic position overlap, so its all-D target is not reduced to an impossible exact operation comparison under `max_edits=2`.",
            "- Full-pool best literature alignment and exact target recall are diagnostics. Their pool-size-controlled counterparts appear in the matched top-K profile.",
            "- This report estimates no stochastic repeat variance; all results are descriptive for the persisted run.",
            "",
        ]
    )
    return "\n".join(lines)


def analyze(
    input_root: Path,
    output_root: Path,
    knowledge_db: Path,
    case_ids: Sequence[str] = CASE_IDS,
    novelty_quantile: float = 0.75,
    methods: Sequence[str] = DEFAULT_METHODS,
    analysis_id: str = "offline_8case_proposal_metrics_v2",
) -> dict[str, Any]:
    selected_cases = tuple(case_ids)
    selected_methods = tuple(methods)
    unknown = sorted(set(selected_cases) - set(CASE_IDS))
    if unknown:
        raise ProposalMetricsError(f"unsupported cases: {unknown}")
    if not selected_methods or len(selected_methods) != len(set(selected_methods)):
        raise ProposalMetricsError("methods must be a non-empty sequence without duplicates")
    if not all(isinstance(method, str) and method for method in selected_methods):
        raise ProposalMetricsError("methods must contain non-empty strings")
    if not 0.0 < novelty_quantile < 1.0:
        raise ProposalMetricsError("novelty quantile must be between 0 and 1")

    manifest = load_manifest(DEFAULT_MANIFEST)
    manifest_cases = {str(case["case_id"]): case for case in manifest["cases"]}
    validator = GenerationRuleValidator()
    targets = {
        case_id: _target_info(manifest_cases[case_id], validator) for case_id in selected_cases
    }
    references = load_historical_references(knowledge_db)
    loaded: dict[tuple[str, str], tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]] = {}
    all_candidates: list[dict[str, Any]] = []
    for case_id in selected_cases:
        for method in selected_methods:
            slots, candidates, resource_usage = _load_method_records(input_root, case_id, method)
            target = targets[case_id]
            for candidate in candidates:
                operations = candidate.get("operations") or []
                alignment = operation_alignment(operations, target["expected_operations"])
                candidate.update(alignment)
                try:
                    candidate["exact_target"] = (
                        operation_semantic_fingerprint(operations) == target["target_signature"]
                    )
                except (TypeError, ValueError):
                    candidate["exact_target"] = False
                candidate["parent_sequence"] = target["parent_sequence"]
                candidate["case_id"] = case_id
                candidate["method"] = method
            add_historical_novelty(candidates, references)
            loaded[(case_id, method)] = (target, slots, candidates, resource_usage)
            all_candidates.extend(candidates)

    novelty_values = [
        float(item["historical_novelty"])
        for item in all_candidates
        if item.get("historical_novelty") is not None
    ]
    novelty_threshold = _quantile(novelty_values, novelty_quantile)
    case_summaries: list[dict[str, Any]] = []
    matched_portfolio_profiles: list[dict[str, Any]] = []
    slot_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    for case_id in selected_cases:
        candidates_by_method: dict[str, Sequence[Mapping[str, Any]]] = {}
        for method in selected_methods:
            target, slots, candidates, resource_usage = loaded[(case_id, method)]
            case_summaries.append(
                _case_summary(target, method, slots, candidates, resource_usage, novelty_threshold)
            )
            candidates_by_method[method] = candidates
            slot_rows.extend(slots)
            candidate_rows.extend(candidates)
        matched_portfolio_profiles.extend(
            _matched_portfolio_profiles(case_id, candidates_by_method, selected_methods)
        )

    summary = {
        "analysis_id": analysis_id,
        "status": "COMPLETED",
        "input_root": str(input_root),
        "output_root": str(output_root),
        "cases": list(selected_cases),
        "methods": {
            method: _aggregate_method(case_summaries, method) for method in selected_methods
        },
        "novelty": {
            "reference_database": str(knowledge_db),
            "reference_card_count": len(references),
            "quantile": novelty_quantile,
            "threshold": novelty_threshold,
        },
        "matched_portfolios": {
            "requested_k": MATCHED_PORTFOLIO_K,
            "selection_rule": "objective_delta_descending_then_candidate_id",
            "case_profiles": matched_portfolio_profiles,
            "methods": {
                method: _aggregate_matched_portfolios(matched_portfolio_profiles, method)
                for method in selected_methods
            },
        },
        "case_summaries": case_summaries,
        "files": {
            "slot_metrics": "slot_metrics.csv",
            "candidate_metrics": "candidate_metrics.csv",
            "case_metrics": "case_metrics.csv",
            "matched_portfolio_metrics": "matched_portfolio_metrics.csv",
            "report": "REPORT.md",
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    _write_json(output_root / "summary.json", summary)
    _write_csv(
        output_root / "slot_metrics.csv",
        [_clean_candidate_row(row) for row in slot_rows],
        (
            "case_id",
            "method",
            "proposal_index",
            "status",
            "candidate_id",
            "effect_direction",
            "p_improve",
            "p_neutral",
            "p_worsen",
            "objective_delta",
            "uncertainty",
            "operations_json",
        ),
    )
    _write_csv(
        output_root / "candidate_metrics.csv",
        [_clean_candidate_row(row) for row in candidate_rows],
        (
            "case_id",
            "method",
            "proposal_index",
            "status",
            "candidate_id",
            "effect_direction",
            "p_improve",
            "p_neutral",
            "p_worsen",
            "objective_delta",
            "uncertainty",
            "exact_target",
            "type_recall",
            "normalized_recall",
            "macro_recall",
            "mechanism_score",
            "site_score",
            "parameter_score",
            "graded_similarity",
            "nearest_reference_similarity",
            "historical_novelty",
            "nearest_reference_id",
            "operations_json",
        ),
    )
    case_rows = [
        {
            "case_id": item["case_id"],
            "method": item["method"],
            "literature_effect_direction": item["literature_effect_direction"],
            "slot_count": item["slot_count"],
            "unique_valid_count": item["unique_valid_count"],
            "ni_count": item["ni_count"],
            "strict_improve_count": item["strict_improve_count"],
            "ni_slot_yield": item["ni_slot_yield"],
            "strict_improve_slot_yield": item["strict_improve_slot_yield"],
            "unique_valid_yield": item["unique_valid_yield"],
            "ni_conditional_rate": item["ni_conditional_rate"],
            "soft_ni_slot_mean": item["soft_ni_slot_mean"],
            "soft_half_slot_mean": item["soft_half_slot_mean"],
            "signed_direction_slot_mean": item["signed_direction_slot_mean"],
            "objective_delta_mean": item["objective_delta_mean"],
            "objective_delta_best": item["objective_delta_best"],
            "exact_target_found": item["literature_alignment"]["exact_target_found"],
            "best_mechanism_score": item["literature_alignment"]["best_mechanism_score"],
            "best_site_score": item["literature_alignment"]["best_site_score"],
            "best_parameter_score": item["literature_alignment"]["best_parameter_score"],
            "best_graded_similarity": item["literature_alignment"]["best_graded_similarity"],
            "mean_top10_graded_similarity": item["literature_alignment"]["mean_top10_graded_similarity"],
            "historical_novelty_mean": item["historical_novelty"]["mean"],
            "historical_novelty_median": item["historical_novelty"]["median"],
            "valid_novelty_slot_utility": item["historical_novelty"]["valid_slot_utility"],
            "ni_novelty_slot_utility": item["historical_novelty"]["ni_slot_utility"],
            "half_neutral_novelty_slot_utility": item["historical_novelty"][
                "half_neutral_slot_utility"
            ],
            "novel_ni_count": item["historical_novelty"]["novel_ni_count"],
            "novel_ni_slot_yield": item["historical_novelty"]["novel_ni_slot_yield"],
            "operation_type_count": item["diversity"]["all"]["operation_type_count"],
            "operation_type_entropy": item["diversity"]["all"]["operation_type_entropy"],
            "mean_pairwise_event_distance": item["diversity"]["all"]["mean_pairwise_event_distance"],
            "model_call_count": item["resource_usage"]["model_call_count"],
            "tool_call_count": item["resource_usage"]["tool_call_count"],
            "total_tokens": item["resource_usage"]["total_tokens"],
        }
        for item in case_summaries
    ]
    _write_csv(output_root / "case_metrics.csv", case_rows, tuple(case_rows[0]) if case_rows else ())
    matched_rows = [
        {
            "case_id": item["case_id"],
            "method": item["method"],
            "requested_k": item["requested_k"],
            "effective_k": item["effective_k"],
            "available_unique_count": item["available_unique_count"],
            "selection_rule": item["selection_rule"],
            "ni_rate": item["ni_rate"],
            "strict_improve_rate": item["strict_improve_rate"],
            "soft_half_mean": item["soft_half_mean"],
            "mean_historical_novelty": item["mean_historical_novelty"],
            "mean_graded_literature_similarity": item["mean_graded_literature_similarity"],
            "exact_target_recall": item["exact_target_recall"],
            "operation_type_count": item["diversity"]["operation_type_count"],
            "effective_operation_type_count": item["diversity"]["effective_operation_type_count"],
            "macro_category_coverage": item["diversity"]["macro_category_coverage"],
            "mean_pairwise_event_distance": item["diversity"]["mean_pairwise_event_distance"],
        }
        for item in matched_portfolio_profiles
    ]
    _write_csv(
        output_root / "matched_portfolio_metrics.csv",
        matched_rows,
        tuple(matched_rows[0]) if matched_rows else (),
    )
    (output_root / "REPORT.md").write_text(
        _markdown_report(
            summary,
            case_summaries,
            len(references),
            selected_methods,
        ),
        encoding="utf-8",
    )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m single_agent.proposal_metrics")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--knowledge-db", type=Path, default=DEFAULT_KNOWLEDGE_DB)
    parser.add_argument("--case", dest="case_ids", action="append")
    parser.add_argument("--method", dest="methods", action="append")
    parser.add_argument("--novelty-quantile", type=float, default=0.75)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        summary = analyze(
            args.input_root,
            args.output_root,
            args.knowledge_db,
            case_ids=tuple(args.case_ids or CASE_IDS),
            novelty_quantile=args.novelty_quantile,
            methods=tuple(args.methods or DEFAULT_METHODS),
        )
        print(json.dumps(summary["methods"], ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (OSError, ProposalMetricsError, ValueError) as exc:
        print(f"error: {exc}", file=__import__("sys").stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
