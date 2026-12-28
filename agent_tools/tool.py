"""Function-tool contracts and adapters for the minimal AMP design toolset."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from filtering.tool import execute_tool as execute_screening_tool
from generation.combiner import (
    CombinationValidationError,
    candidate_id,
    normalize_operations,
)
from generation.modification_events import modification_event_from_operation
from generation.pipeline import CandidateGenerator
from generation.validator import ContractError, GenerationRuleValidator
from knowledge.evidence import RulesOnlyEvidenceProvider
from knowledge.retrieval import SQLiteEvidenceProvider

from agent_tools.sequence import analyze_sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KNOWLEDGE_DATABASE = (
    PROJECT_ROOT / "artifacts" / "knowledge" / "v1.0.0" / "amp_matched_pairs.sqlite"
)
TOOL_NAMES = (
    "knowledge_retrieval",
    "analyze_sequence",
    "generate_candidates",
    "check_constraints",
    "evaluate_candidates",
)


class _Generator(Protocol):
    def generate(self, raw_request: dict[str, Any]) -> dict[str, Any]: ...


class _ScreeningService(Protocol):
    def screen_file(self, input_path: Path, output_path: Path, **kwargs: Any) -> dict[str, Any]: ...


_OPERATION_TYPES = GenerationRuleValidator().modification_types

KNOWLEDGE_RETRIEVAL_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "knowledge_retrieval",
    "description": (
        "Retrieve deterministic matched-pair AMP modification evidence from the versioned "
        "knowledge base for a parent sequence, target family, and permitted modification types."
    ),
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "parent_sequence",
            "target_family",
            "modification_types",
            "target_species",
            "assay_context",
            "objectives",
            "exclude_evidence_ids",
            "knowledge_database",
            "allow_rules_fallback",
        ],
        "properties": {
            "parent_sequence": {"type": "string"},
            "target_family": {"type": "string", "minLength": 1},
            "modification_types": {
                "type": "array",
                "minItems": 1,
                "uniqueItems": True,
                "items": {"type": "string", "enum": _OPERATION_TYPES},
            },
            "target_species": {"type": ["string", "null"]},
            "assay_context": {"type": ["object", "null"]},
            "objectives": {"type": "array", "items": {"type": "object"}},
            "exclude_evidence_ids": {"type": "array", "items": {"type": "string"}},
            "knowledge_database": {
                "type": ["string", "null"],
                "description": "Workspace-relative SQLite artifact path, or null for the versioned default.",
            },
            "allow_rules_fallback": {
                "type": "boolean",
                "description": "Return explicit rules-only bundles only when the knowledge artifact is unavailable.",
            },
        },
    },
    "strict": False,
}

ANALYZE_SEQUENCE_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "analyze_sequence",
    "description": (
        "Calculate deterministic physicochemical descriptors for a standard linear AMP sequence; "
        "do not use an LLM for charge, mass, pI, hydropathy, or composition."
    ),
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "required": ["sequence"],
        "properties": {"sequence": {"type": "string"}},
    },
    "strict": True,
}

GENERATE_CANDIDATES_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "generate_candidates",
    "description": (
        "Generate rule-valid single-mechanism AMP modification candidates from an existing "
        "generation request. This tool uses the configured model transport and preserves its "
        "structured generation result."
    ),
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "required": ["request"],
        "properties": {"request": {"type": "object"}},
    },
    "strict": False,
}

CHECK_CONSTRAINTS_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "check_constraints",
    "description": (
        "Deterministically validate candidate AMP modification operations, including operation "
        "schemas, sequence-specific legality, instance caps, and chemical-site conflicts."
    ),
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "required": ["parent_sequence", "candidates", "max_operations"],
        "properties": {
            "parent_sequence": {"type": "string"},
            "candidates": {"type": "array", "minItems": 1, "items": {"type": "object"}},
            "max_operations": {
                "type": ["integer", "null"],
                "minimum": 1,
                "maximum": 8,
            },
        },
    },
    "strict": False,
}

EVALUATE_CANDIDATES_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "evaluate_candidates",
    "description": (
        "Score compiled AMP modification candidates with the frozen M2/C-MLP/v8 screening jury. "
        "It writes the full report to the workspace and returns a compact ranked shortlist."
    ),
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "input_path",
            "target_family",
            "output_path",
            "top_k",
            "include_structure_duplicates",
        ],
        "properties": {
            "input_path": {"type": "string"},
            "target_family": {"type": "string"},
            "output_path": {"type": ["string", "null"]},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 100},
            "include_structure_duplicates": {"type": "boolean"},
        },
    },
    "strict": True,
}

AGENT_TOOLS = (
    KNOWLEDGE_RETRIEVAL_TOOL,
    ANALYZE_SEQUENCE_TOOL,
    GENERATE_CANDIDATES_TOOL,
    CHECK_CONSTRAINTS_TOOL,
    EVALUATE_CANDIDATES_TOOL,
)
_TOOLS_BY_NAME = {tool["name"]: tool for tool in AGENT_TOOLS}


def as_chat_completions_tools() -> list[dict[str, Any]]:
    """Return the five contracts in the Chat Completions function-tool envelope."""
    return [
        {"type": "function", "function": {key: value for key, value in tool.items() if key != "type"}}
        for tool in AGENT_TOOLS
    ]


def _arguments(value: str | Mapping[str, Any]) -> dict[str, Any]:
    parsed = json.loads(value) if isinstance(value, str) else dict(value)
    if not isinstance(parsed, dict):
        raise ValueError("tool arguments must be a JSON object")
    return parsed


def _workspace_path(value: str, *, must_exist: bool) -> Path:
    candidate = Path(value)
    resolved = (candidate if candidate.is_absolute() else PROJECT_ROOT / candidate).resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError("tool paths must stay inside the project workspace") from exc
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(f"tool input does not exist: {resolved}")
    return resolved


def _default_objectives() -> list[dict[str, Any]]:
    return [
        {
            "property": "ANTIMICROBIAL_ACTIVITY",
            "desired_trend": "PRESERVE_OR_IMPROVE",
            "priority": 1,
        }
    ]


def _retrieve_knowledge(
    values: Mapping[str, Any], *, knowledge_database: Path | None = None
) -> dict[str, Any]:
    validator = GenerationRuleValidator()
    objectives = list(values["objectives"]) or _default_objectives()
    request = {
        "parent_sequence": values["parent_sequence"],
        "allowed_modifications": list(values["modification_types"]),
        "protected_positions": [],
        "candidate_budget": validator.registry["generation"]["max_candidate_budget"],
        "design_objective": {
            "target_family": values["target_family"],
            "relative_to": "PARENT",
            "objectives": objectives,
        },
    }
    try:
        context = validator.analyze_request(request)
    except ContractError as exc:
        return {"status": "INVALID_REQUEST", "error": exc.as_dict(), "bundles": []}

    requested_path = values.get("knowledge_database")
    database = knowledge_database or (
        _workspace_path(str(requested_path), must_exist=True)
        if requested_path is not None
        else DEFAULT_KNOWLEDGE_DATABASE
    )
    try:
        provider: Any = SQLiteEvidenceProvider(database)
        source = {"mode": "SQLITE", "database": str(database.relative_to(PROJECT_ROOT))}
    except (OSError, RuntimeError, ValueError) as exc:
        if not values["allow_rules_fallback"]:
            raise RuntimeError(f"knowledge retrieval unavailable: {type(exc).__name__}: {exc}") from exc
        provider = RulesOnlyEvidenceProvider(
            status="KNOWLEDGE_UNAVAILABLE", limitation=f"{type(exc).__name__}: {exc}"
        )
        source = {"mode": "RULES_ONLY", "database": None}

    bundles: list[dict[str, Any]] = []
    for modification_type, legal_space in context["applicable_modifications"].items():
        bundle = provider.build_bundle(
            {
                "parent_sequence": context["normalized_request"]["parent_sequence"],
                "modification_type": modification_type,
                "target_family": values["target_family"],
                "target_species": values["target_species"],
                "assay_context": values["assay_context"],
                "legal_space": legal_space,
                "objectives": objectives,
                "exclude_evidence_ids": list(values["exclude_evidence_ids"]),
                "knowledge_version": None,
            }
        )
        bundles.append({"modification_type": modification_type, "bundle": bundle})
    return {
        "status": "SUCCESS",
        "source": source,
        "rule_version": context["rule_version"],
        "parent_sequence": context["normalized_request"]["parent_sequence"],
        "skipped_modification_types": sorted(
            set(values["modification_types"]) - set(context["applicable_modifications"])
        ),
        "bundles": bundles,
    }


def _candidate_operations(candidate: Mapping[str, Any]) -> list[dict[str, Any]]:
    has_single = "operation" in candidate
    has_multiple = "operations" in candidate
    if has_single == has_multiple:
        raise ValueError("candidate must contain exactly one of operation or operations")
    operations = [candidate["operation"]] if has_single else candidate["operations"]
    if not isinstance(operations, list) or not operations or not all(
        isinstance(operation, dict) for operation in operations
    ):
        raise ValueError("candidate operations must be a non-empty array of objects")
    return operations


def _check_constraints(values: Mapping[str, Any]) -> dict[str, Any]:
    validator = GenerationRuleValidator()
    max_operations = values["max_operations"]
    results: list[dict[str, Any]] = []
    for index, raw_candidate in enumerate(values["candidates"]):
        raw_id = raw_candidate.get("candidate_id") if isinstance(raw_candidate, Mapping) else None
        try:
            if not isinstance(raw_candidate, Mapping):
                raise ValueError("candidate must be an object")
            operations = _candidate_operations(raw_candidate)
            normalized = normalize_operations(
                validator,
                str(values["parent_sequence"]),
                operations,
                min_operations=1,
                max_operations=max_operations,
            )
            identity: Any = normalized[0] if len(normalized) == 1 else normalized
            results.append(
                {
                    "index": index,
                    "candidate_id": raw_id,
                    "valid": True,
                    "canonical_candidate_id": candidate_id(str(values["parent_sequence"]), identity),
                    "normalized_operations": normalized,
                    "modification_events": [
                        modification_event_from_operation(operation) for operation in normalized
                    ],
                    "violations": [],
                }
            )
        except (CombinationValidationError, ContractError, KeyError, TypeError, ValueError) as exc:
            results.append(
                {
                    "index": index,
                    "candidate_id": raw_id,
                    "valid": False,
                    "canonical_candidate_id": None,
                    "normalized_operations": [],
                    "modification_events": [],
                    "violations": [
                        {
                            "code": getattr(exc, "code", "INVALID_CANDIDATE"),
                            "message": str(exc),
                            "site": getattr(exc, "site", None),
                        }
                    ],
                }
            )
    valid_count = sum(item["valid"] for item in results)
    return {
        "status": "SUCCESS" if valid_count == len(results) else "PARTIAL_SUCCESS",
        "parent_sequence": values["parent_sequence"],
        "summary": {"candidate_count": len(results), "valid_count": valid_count},
        "candidates": results,
    }


def _evaluate_candidates(
    values: Mapping[str, Any], *, screening_service: _ScreeningService | None = None
) -> dict[str, Any]:
    return execute_screening_tool(
        "screen_amp_candidates",
        {
            "input_path": values["input_path"],
            "target_family_head": values["target_family"],
            "output_path": values["output_path"],
            "top_k": values["top_k"],
            "include_structure_duplicates": values["include_structure_duplicates"],
        },
        service=screening_service,
    )


def execute_tool(
    name: str,
    arguments: str | Mapping[str, Any],
    *,
    generator: _Generator | None = None,
    screening_service: _ScreeningService | None = None,
    knowledge_database: Path | None = None,
) -> dict[str, Any]:
    """Execute one of the five tools; optional dependencies make the boundary unit-testable."""
    if name not in _TOOLS_BY_NAME:
        raise ValueError(f"unknown tool: {name}")
    values = _arguments(arguments)
    if name == "knowledge_retrieval":
        return _retrieve_knowledge(values, knowledge_database=knowledge_database)
    if name == "analyze_sequence":
        return analyze_sequence(str(values["sequence"]))
    if name == "generate_candidates":
        runner = generator or CandidateGenerator()
        if (
            generator is None
            and os.environ.get("SLURM_JOB_ID")
            and runner.config.transport != "filesystem"
        ):
            raise RuntimeError(
                "generate_candidates on a compute node requires AMP_GENERATION_TRANSPORT=filesystem"
            )
        return runner.generate(dict(values["request"]))
    if name == "check_constraints":
        return _check_constraints(values)
    return _evaluate_candidates(values, screening_service=screening_service)
