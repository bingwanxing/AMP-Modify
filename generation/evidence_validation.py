"""Validate and trace Stage 2 references to the current EvidenceBundle."""

from __future__ import annotations

from typing import Any

from generation.validator import canonical_json


MATCHED_BASES = {"MATCHED_PAIR_AND_FEATURES", "MATCHED_PAIR_ONLY"}
EMPTY_EVIDENCE_BASES = {"FEATURES_ONLY", "RULES_ONLY_NO_EVIDENCE"}


def _operation_identity(operation: dict[str, Any]) -> str:
    normalized = dict(operation)
    for field in ("positions", "cysteine_positions"):
        if field in normalized:
            normalized[field] = sorted(normalized[field])
    return canonical_json(normalized)


def validate_evidence_references(
    response: dict[str, Any],
    evidence_bundle: dict[str, Any],
    modification_type: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Filter invalid references and return metadata keyed by raw operation JSON."""

    examples = {item["evidence_id"]: item for item in evidence_bundle.get("examples", [])}
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    metadata: dict[str, dict[str, Any]] = {}
    for index, instruction in enumerate(response.get("instructions", [])):
        evidence_ids = instruction.get("supporting_evidence_ids")
        basis = instruction.get("selection_basis")
        issues: list[str] = []
        if not isinstance(evidence_ids, list):
            issues.append("supporting_evidence_ids must be an array")
            evidence_ids = []
        missing = sorted(set(evidence_ids) - set(examples))
        if missing:
            issues.append(f"evidence IDs are not present in the current bundle: {missing}")
        mismatched = sorted(
            evidence_id
            for evidence_id in evidence_ids
            if evidence_id in examples
            and examples[evidence_id]["historical_operation"].get("type") != modification_type
        )
        if mismatched:
            issues.append(f"evidence mechanism does not match {modification_type}: {mismatched}")
        if basis in MATCHED_BASES and not evidence_ids:
            issues.append(f"{basis} requires at least one supporting evidence ID")
        if basis in EMPTY_EVIDENCE_BASES and evidence_ids:
            issues.append(f"{basis} requires an empty evidence ID array")
        if issues:
            rejected.append(
                {
                    "index": index,
                    "valid": False,
                    "code": "EVIDENCE_REFERENCE_INVALID",
                    "issues": [
                        {"path": f"$.instructions[{index}]", "message": message}
                        for message in issues
                    ],
                }
            )
            continue
        accepted.append(instruction)
        metadata[_operation_identity(instruction["operation"])] = {
            "supporting_evidence_ids": list(evidence_ids),
            "selection_basis": basis,
            "selection_trace": {
                "knowledge_version": evidence_bundle.get("knowledge_version"),
                "evidence_bundle_hash": evidence_bundle["bundle_hash"],
                "supporting_evidence_ids": list(evidence_ids),
                "evidence_coverage_status": evidence_bundle["coverage"]["status"],
                "selection_basis": basis,
                "feature_version": evidence_bundle.get("parent_features", {}).get("feature_version"),
                "retrieval_config_version": evidence_bundle["retrieval_config_version"],
                "prompt_context_version": "stage2-evidence-v1",
            },
        }
    return {"instructions": accepted}, rejected, metadata


def merge_instruction_metadata(
    normalized_instructions: list[dict[str, Any]],
    previous: list[dict[str, Any]],
    current_metadata: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    previous_metadata = {
        _operation_identity(item["operation"]): {
            key: item[key]
            for key in ("supporting_evidence_ids", "selection_basis", "selection_trace")
        }
        for item in previous
    }
    merged: list[dict[str, Any]] = []
    for item in normalized_instructions:
        identity = _operation_identity(item["operation"])
        metadata = previous_metadata.get(identity) or current_metadata.get(identity)
        if metadata is None:
            raise RuntimeError("validated instruction has no evidence metadata")
        merged.append({"operation": item["operation"], **metadata})
    return merged
