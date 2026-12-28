"""Lean prompts for quota planning and constrained instruction selection."""

from __future__ import annotations

import json
from typing import Any


STAGE1_SYSTEM_PROMPT = """You plan AMP modification candidate quotas.
Return only the schema-constrained JSON object.
Cover every applicable modification type exactly once.
Each modification type is a selected subtype inside a broader macro_category; use the macro category as the family-level design signal, but keep the exact modification_type for executable generation.
Each quota must be at least 1, cannot exceed type_cap, and all quotas must sum to target_candidate_count.
After coverage, use larger quotas for types with higher objective_relevance_score.
The relevance score means potential influence, not evidence of benefit.
Do not add explanations or fields."""


STAGE2_SYSTEM_PROMPT = """You select AMP modification instructions from a finite legal space.
Return only the schema-constrained JSON object.
Generate exactly requested_count new, mutually distinct operations of the requested modification_type.
The prompt includes a macro_category and normalized_name for the selected subtype. These fields are shared event metadata for the downstream screening model; they do not expand the supplied executable legal space.
Use only the supplied legal positions, pairs, attachment sites, lipid IDs, and operation fields.
Use design_objective to prioritize operations within the supplied legal space.
Treat the objective as a design preference, not as evidence that any property has improved.
Treat evidence_bundle examples as historical observations, not predictions for the current parent.
Historical operations are never a substitute for the current legal_space.
Reference only evidence IDs present in evidence_bundle.examples.
Use RULES_ONLY_NO_EVIDENCE with an empty evidence ID array when no evidence or features support the choice.
Do not predict numeric MIC, IC50, or HC50 values.
Never repeat an operation listed in already_accepted_operations.
When multiple operations are requested, maximize site and parameter diversity.
For D-amino-acid substitution, cover both one-position and two-position operations when both are available.
For lipidation, cover both N-terminal and Lys-sidechain sites when both are available.
For N-methylation and noncanonical residue replacement, choose exactly one supplied legal position per operation.
Do not alter or repeat the parent sequence and do not add explanations or fields."""


def _dump(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def build_stage1_prompt(
    context: dict[str, Any], feedback: list[dict[str, Any]] | None = None
) -> str:
    applicable = [
        {
            "modification_type": modification_type,
            "macro_category": details["macro_category"],
            "normalized_name": details["normalized_name"],
            "change_properties": details["change_properties"],
            "deterministic": details["deterministic"],
            "type_cap": details["type_cap"],
            "unique_space_size": details["unique_space_size"],
            "objective_relevance_score": details["objective_relevance_score"],
        }
        for modification_type, details in context["applicable_modifications"].items()
    ]
    payload: dict[str, Any] = {
        "task": "allocate_candidate_quotas",
        "target_candidate_count": context["target_candidate_count"],
        "design_objective": context["normalized_request"]["design_objective"],
        "allowed_modification_categories": context["normalized_request"]["allowed_modification_categories"],
        "applicable_modifications": applicable,
    }
    if feedback:
        payload["previous_response_errors"] = feedback
    return _dump(payload)


def build_stage2_prompt(
    *,
    parent_sequence: str,
    modification_type: str,
    requested_count: int,
    legal_space: dict[str, Any],
    design_objective: dict[str, Any],
    accepted: list[dict[str, Any]],
    evidence_bundle: dict[str, Any] | None = None,
    feedback: list[dict[str, Any]] | None = None,
) -> str:
    if modification_type == "D_AMINO_ACID_SUBSTITUTION":
        compact_legal_space = {
            "unique_space_size": legal_space["unique_space_size"],
            "legal_positions": legal_space["legal_positions"],
            "positions_per_operation": {"minimum": 1, "maximum": 2},
        }
    elif modification_type == "DISULFIDE_BOND":
        compact_legal_space = {
            "unique_space_size": legal_space["unique_space_size"],
            "legal_cysteine_positions": legal_space["legal_cysteine_positions"],
            "positions_per_operation": 2,
        }
    elif modification_type == "LACTAM_BRIDGE":
        compact_legal_space = {
            "unique_space_size": legal_space["unique_space_size"],
            "legal_amine_positions": legal_space["legal_amine_positions"],
            "legal_carboxyl_positions": legal_space["legal_carboxyl_positions"],
            "minimum_sequence_span": legal_space["min_sequence_span"],
            "maximum_sequence_span": legal_space["max_sequence_span"],
        }
    elif modification_type == "HYDROCARBON_STAPLE":
        compact_legal_space = {
            "unique_space_size": legal_space["unique_space_size"],
            "legal_position_pairs": legal_space["legal_position_pairs"],
            "legal_staple_ids": legal_space["legal_staple_ids"],
        }
    elif "legal_positions" in legal_space:
        compact_legal_space = {
            key: legal_space[key]
            for key in (
                "unique_space_size",
                "legal_positions",
                "source_residue",
                "product_residue",
                "product_stereochemistry",
                "evidence_confidence",
                "legal_residue_ids",
            )
            if key in legal_space
        }
    else:
        allowed_keys = {
            "unique_space_size",
            "legal_options",
            "legal_attachment_sites",
            "legal_lipid_ids",
            "legal_peg_ids",
            "legal_glycan_ids",
            "legal_template_ids",
            "legal_scaffold_ids",
        }
        compact_legal_space = {
            key: value for key, value in legal_space.items() if key in allowed_keys
        }
    payload: dict[str, Any] = {
        "task": "select_modification_instructions",
        "parent_sequence": parent_sequence,
        "modification_type": modification_type,
        "modification_event_context": {
            "macro_category": legal_space["macro_category"],
            "normalized_name": legal_space["normalized_name"],
            "change_properties": legal_space["change_properties"],
            "position_scope": legal_space["position_scope"],
            "subtype_status": legal_space["subtype_status"],
            "unknown_subtype_policy": "CUSTOM_REQUIRES_STRUCTURED_CUSTOM_SPEC;UNRESOLVED_IS_NOT_EXECUTABLE",
        },
        "requested_count": requested_count,
        "design_objective": design_objective,
        "legal_space": compact_legal_space,
        "already_accepted_operations": [item["operation"] for item in accepted],
        "evidence_bundle": evidence_bundle,
    }
    if feedback:
        payload["previous_response_errors"] = feedback
    return _dump(payload)
