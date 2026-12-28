"""Offline held-out retrieval diagnostics for the V1 knowledge artifact."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable

from generation.validator import GenerationRuleValidator, canonical_json
from knowledge.retrieval import MatchedPairRetriever
from knowledge.store import KnowledgeStore


DEFAULT_ROLES = (
    "validation_holdout",
    "test_holdout",
    "seen_scaffold_external",
    "strict_external",
)


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    ranks = [row["exact_operation_rank"] for row in rows if row["exact_operation_rank"]]
    return {
        "query_count": total,
        "evidence_available_count": sum(bool(row["example_count"]) for row in rows),
        "high_confidence_count": sum(
            row["coverage_status"] == "HIGH_CONFIDENCE_AVAILABLE" for row in rows
        ),
        "exact_operation_top1_recall": round(sum(rank <= 1 for rank in ranks) / total, 6) if total else 0.0,
        "exact_operation_top3_recall": round(sum(rank <= 3 for rank in ranks) / total, 6) if total else 0.0,
        "exact_operation_top6_recall": round(sum(rank <= 6 for rank in ranks) / total, 6) if total else 0.0,
        "exact_operation_mrr": round(sum(1.0 / rank for rank in ranks) / total, 6) if total else 0.0,
        "coverage_status_counts": dict(sorted(Counter(row["coverage_status"] for row in rows).items())),
    }


def evaluate_retrieval(
    store: KnowledgeStore,
    *,
    roles: Iterable[str] = DEFAULT_ROLES,
) -> dict[str, Any]:
    """Evaluate evidence retrieval only; this is not the GPT A-D ablation."""

    roles = tuple(roles)
    retriever = MatchedPairRetriever(store)
    validator = GenerationRuleValidator()
    results: list[dict[str, Any]] = []
    skipped = Counter()
    for record in store.iter_heldout_records(roles):
        sequence = record.get("parent_sequence")
        operation = record.get("operation")
        modification_type = record.get("modification_type")
        if not sequence or not operation or not modification_type:
            skipped["MISSING_NORMALIZED_OPERATION"] += 1
            continue
        request = {
            "parent_sequence": sequence,
            "allowed_modifications": [modification_type],
            "candidate_budget": 1,
            "design_objective": {
                "target_family": record["target_family"],
                "relative_to": "PARENT",
                "objectives": [
                    {
                        "property": "ANTIMICROBIAL_ACTIVITY",
                        "desired_trend": "IMPROVE",
                        "priority": 1,
                    }
                ],
            },
        }
        try:
            context = validator.analyze_request(request)
        except ValueError:
            skipped["HELDOUT_PARENT_OR_OPERATION_NOT_APPLICABLE"] += 1
            continue
        legal_space = context["applicable_modifications"][modification_type]
        bundle = retriever.build_bundle(
            {
                "parent_sequence": sequence,
                "modification_type": modification_type,
                "target_family": record["target_family"],
                "target_species": record.get("target_species"),
                "assay_context": None,
                "legal_space": legal_space,
                "objectives": request["design_objective"]["objectives"],
                "exclude_evidence_ids": [],
                "knowledge_version": store.knowledge_version,
            }
        )
        known = canonical_json(operation)
        rank = next(
            (
                index
                for index, example in enumerate(bundle["examples"], start=1)
                if canonical_json(example["historical_operation"]) == known
            ),
            None,
        )
        similarities = [
            example["relevance"]["sequence_identity"] * example["relevance"]["paired_coverage"]
            for example in bundle["examples"]
        ]
        results.append(
            {
                "evidence_record_id": record["evidence_record_id"],
                "source_collection": record["source_collection"],
                "evaluation_role": record["evaluation_role"],
                "modification_type": modification_type,
                "target_family": record["target_family"],
                "effect_label": record["effect_label"],
                "coverage_status": bundle["coverage"]["status"],
                "example_count": len(bundle["examples"]),
                "exact_operation_rank": rank,
                "maximum_sequence_similarity": max(similarities) if similarities else 0.0,
            }
        )
    grouped: dict[str, dict[str, Any]] = {}
    for field in ("modification_type", "target_family", "source_collection", "evaluation_role"):
        values: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in results:
            values[str(row[field])].append(row)
        grouped[field] = {key: _metrics(items) for key, items in sorted(values.items())}
    return {
        "evaluation_scope": "OFFLINE_RETRIEVAL_PRECHECK_NOT_GPT_ABLATION",
        "knowledge_version": store.knowledge_version,
        "roles": list(roles),
        "overall": _metrics(results),
        "stratified": grouped,
        "skipped_counts": dict(sorted(skipped.items())),
        "records": results,
    }
