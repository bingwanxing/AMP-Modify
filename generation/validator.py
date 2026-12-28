#!/usr/bin/env python3
"""Validate generation JSON contracts and sequence-dependent modification rules."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from generation.modification_events import (
    MODIFICATION_METADATA,
    TAXONOMY,
    modification_metadata,
)


ROOT = Path(__file__).resolve().parent
ASSETS_ROOT = Path(os.environ.get("AMP_GENERATION_ASSETS_ROOT", ROOT)).resolve()
DEFAULT_REGISTRY = ASSETS_ROOT / "rules" / "modification_rules.v1.json"
REGISTRY_SCHEMA = ASSETS_ROOT / "schemas" / "rule-registry.schema.json"
REQUEST_SCHEMA = ASSETS_ROOT / "schemas" / "generation-request.schema.json"
STAGE1_SCHEMA = ASSETS_ROOT / "schemas" / "stage1-response.schema.json"
OPERATION_SCHEMA = ASSETS_ROOT / "schemas" / "operation.schema.json"

STAGE2_SCHEMAS = {
    "C_TERMINAL_AMIDATION": ROOT / "schemas" / "stage2" / "c-terminal-amidation.response.schema.json",
    "N_TERMINAL_ACETYLATION": ROOT / "schemas" / "stage2" / "n-terminal-acetylation.response.schema.json",
    "D_AMINO_ACID_SUBSTITUTION": ROOT / "schemas" / "stage2" / "d-amino-acid-substitution.response.schema.json",
    "LIPIDATION": ROOT / "schemas" / "stage2" / "lipidation.response.schema.json",
    "DISULFIDE_BOND": ROOT / "schemas" / "stage2" / "disulfide-bond.response.schema.json",
    "HEAD_TO_TAIL_CYCLIZATION": ROOT / "schemas" / "stage2" / "head-to-tail-cyclization.response.schema.json",
    "LACTAM_BRIDGE": ROOT / "schemas" / "stage2" / "lactam-bridge.response.schema.json",
    "N_METHYLATION": ROOT / "schemas" / "stage2" / "n-methylation.response.schema.json",
    "ORNITHINE": ROOT / "schemas" / "stage2" / "ornithine.response.schema.json",
    "D_ORNITHINE": ROOT / "schemas" / "stage2" / "d-ornithine.response.schema.json",
    "DIAMINOBUTYRIC_ACID": ROOT / "schemas" / "stage2" / "diaminobutyric-acid.response.schema.json",
    "D_DIAMINOBUTYRIC_ACID": ROOT / "schemas" / "stage2" / "d-diaminobutyric-acid.response.schema.json",
    "DIAMINOPROPIONIC_ACID": ROOT / "schemas" / "stage2" / "diaminopropionic-acid.response.schema.json",
    "NORLEUCINE": ROOT / "schemas" / "stage2" / "norleucine.response.schema.json",
    "HYDROCARBON_STAPLE": ROOT / "schemas" / "stage2" / "hydrocarbon-staple.response.schema.json",
    "NONCANONICAL_RESIDUE_SUBSTITUTION": ROOT / "schemas" / "stage2" / "noncanonical-residue-substitution.response.schema.json",
    "PEGYLATION": ROOT / "schemas" / "stage2" / "pegylation.response.schema.json",
    "GLYCOSYLATION": ROOT / "schemas" / "stage2" / "glycosylation.response.schema.json",
    "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION": ROOT / "schemas" / "stage2" / "glutamate-sidechain-cyclization.response.schema.json",
    "BRANCHED_LIPIDATION": ROOT / "schemas" / "stage2" / "branched-lipidation.response.schema.json",
}
if ASSETS_ROOT != ROOT:
    STAGE2_SCHEMAS = {
        kind: ASSETS_ROOT / path.relative_to(ROOT)
        for kind, path in STAGE2_SCHEMAS.items()
    }

if "CANONICAL_RESIDUE_SUBSTITUTION" in MODIFICATION_METADATA:
    STAGE2_SCHEMAS["CANONICAL_RESIDUE_SUBSTITUTION"] = ASSETS_ROOT / "schemas/stage2/canonical-residue-substitution.response.schema.json"

RESIDUE_REPLACEMENT_TYPES = (
    "ORNITHINE",
    "D_ORNITHINE",
    "DIAMINOBUTYRIC_ACID",
    "D_DIAMINOBUTYRIC_ACID",
    "DIAMINOPROPIONIC_ACID",
    "NORLEUCINE",
)


@dataclass(frozen=True)
class Issue:
    path: str
    message: str

    def as_dict(self) -> dict[str, str]:
        return {"path": self.path, "message": self.message}


class ContractError(ValueError):
    def __init__(self, code: str, issues: list[Issue]):
        self.code = code
        self.issues = issues
        message = "; ".join(f"{issue.path}: {issue.message}" for issue in issues)
        super().__init__(f"{code}: {message}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": False,
            "code": self.code,
            "issues": [issue.as_dict() for issue in self.issues],
        }


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


class LocalSchemaValidator:
    """Small validator for the JSON Schema keywords used by this project."""

    def __init__(self) -> None:
        self._cache: dict[Path, Any] = {}

    def validate(self, instance: Any, schema_path: Path) -> list[Issue]:
        schema_path = schema_path.resolve()
        schema = self._load_schema(schema_path)
        return self._validate(instance, schema, schema_path, "$")

    def assert_valid(self, instance: Any, schema_path: Path) -> None:
        issues = self.validate(instance, schema_path)
        if issues:
            raise ContractError("SCHEMA_VALIDATION_FAILED", issues)

    def _load_schema(self, path: Path) -> Any:
        path = path.resolve()
        if path not in self._cache:
            self._cache[path] = load_json(path)
        return self._cache[path]

    def _resolve_ref(self, ref: str, current_path: Path) -> tuple[Any, Path]:
        if ref.startswith("http://") or ref.startswith("https://"):
            raise ValueError(f"remote $ref is not supported: {ref}")

        file_part, separator, fragment = ref.partition("#")
        target_path = (current_path.parent / file_part).resolve() if file_part else current_path
        target = self._load_schema(target_path)
        if separator and fragment:
            if not fragment.startswith("/"):
                raise ValueError(f"unsupported JSON pointer: #{fragment}")
            for token in fragment[1:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                target = target[token]
        return target, target_path

    def _validate(self, instance: Any, schema: Any, schema_path: Path, path: str) -> list[Issue]:
        if isinstance(schema, bool):
            return [] if schema else [Issue(path, "value is rejected by boolean schema")]
        if not isinstance(schema, dict):
            return [Issue(path, "schema must be an object or boolean")]

        issues: list[Issue] = []

        if "$ref" in schema:
            try:
                target, target_path = self._resolve_ref(schema["$ref"], schema_path)
            except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
                return [Issue(path, f"cannot resolve $ref {schema['$ref']!r}: {exc}")]
            issues.extend(self._validate(instance, target, target_path, path))

        if "allOf" in schema:
            for subschema in schema["allOf"]:
                issues.extend(self._validate(instance, subschema, schema_path, path))

        if "oneOf" in schema:
            branch_results = [self._validate(instance, branch, schema_path, path) for branch in schema["oneOf"]]
            matching = sum(not branch_issues for branch_issues in branch_results)
            if matching != 1:
                issues.append(Issue(path, f"must match exactly one oneOf branch; matched {matching}"))

        expected_type = schema.get("type")
        if expected_type is not None and not self._matches_type(instance, expected_type):
            return issues + [Issue(path, f"expected type {expected_type}, got {type(instance).__name__}")]

        if "const" in schema and instance != schema["const"]:
            issues.append(Issue(path, f"must equal {schema['const']!r}"))
        if "enum" in schema and instance not in schema["enum"]:
            issues.append(Issue(path, f"must be one of {schema['enum']!r}"))

        if isinstance(instance, str):
            if "minLength" in schema and len(instance) < schema["minLength"]:
                issues.append(Issue(path, f"length must be >= {schema['minLength']}"))
            if "maxLength" in schema and len(instance) > schema["maxLength"]:
                issues.append(Issue(path, f"length must be <= {schema['maxLength']}"))
            if "pattern" in schema and re.search(schema["pattern"], instance) is None:
                issues.append(Issue(path, f"must match pattern {schema['pattern']!r}"))

        if self._is_number(instance):
            if "minimum" in schema and instance < schema["minimum"]:
                issues.append(Issue(path, f"must be >= {schema['minimum']}"))
            if "maximum" in schema and instance > schema["maximum"]:
                issues.append(Issue(path, f"must be <= {schema['maximum']}"))

        if isinstance(instance, list):
            if "minItems" in schema and len(instance) < schema["minItems"]:
                issues.append(Issue(path, f"must contain at least {schema['minItems']} items"))
            if "maxItems" in schema and len(instance) > schema["maxItems"]:
                issues.append(Issue(path, f"must contain at most {schema['maxItems']} items"))
            if schema.get("uniqueItems"):
                serialized = [canonical_json(item) for item in instance]
                if len(serialized) != len(set(serialized)):
                    issues.append(Issue(path, "items must be unique"))
            if "items" in schema:
                for index, item in enumerate(instance):
                    issues.extend(self._validate(item, schema["items"], schema_path, f"{path}[{index}]"))

        if isinstance(instance, dict):
            required = schema.get("required", [])
            for key in required:
                if key not in instance:
                    issues.append(Issue(path, f"missing required property {key!r}"))

            properties = schema.get("properties", {})
            for key, value in instance.items():
                child_path = f"{path}.{key}"
                if key in properties:
                    issues.extend(self._validate(value, properties[key], schema_path, child_path))
                elif schema.get("additionalProperties") is False:
                    issues.append(Issue(child_path, "additional property is not allowed"))
                elif isinstance(schema.get("additionalProperties"), dict):
                    issues.extend(
                        self._validate(value, schema["additionalProperties"], schema_path, child_path)
                    )

        return issues

    @staticmethod
    def _matches_type(instance: Any, expected: str | list[str]) -> bool:
        if isinstance(expected, list):
            return any(LocalSchemaValidator._matches_type(instance, item) for item in expected)
        checks = {
            "object": lambda value: isinstance(value, dict),
            "array": lambda value: isinstance(value, list),
            "string": lambda value: isinstance(value, str),
            "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
            "number": LocalSchemaValidator._is_number,
            "boolean": lambda value: isinstance(value, bool),
            "null": lambda value: value is None,
        }
        return checks[expected](instance)

    @staticmethod
    def _is_number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)


class GenerationRuleValidator:
    def __init__(self, registry_path: Path = DEFAULT_REGISTRY) -> None:
        self.schema_validator = LocalSchemaValidator()
        self.registry_path = registry_path.resolve()
        self.registry = load_json(self.registry_path)
        self.schema_validator.assert_valid(self.registry, REGISTRY_SCHEMA)
        self._validate_registry_consistency()

    @property
    def modification_types(self) -> list[str]:
        return list(self.registry["modifications"])

    def analyze_request(self, raw_request: dict[str, Any]) -> dict[str, Any]:
        request = dict(raw_request)
        if isinstance(request.get("parent_sequence"), str):
            request["parent_sequence"] = request["parent_sequence"].strip()
        design_objective = request.get("design_objective")
        if isinstance(design_objective, dict):
            design_objective = dict(design_objective)
            if isinstance(design_objective.get("target_family"), str):
                design_objective["target_family"] = design_objective[
                    "target_family"
                ].strip()
            if isinstance(design_objective.get("objectives"), list):
                design_objective["objectives"] = [
                    dict(item) if isinstance(item, dict) else item
                    for item in design_objective["objectives"]
                ]
            request["design_objective"] = design_objective
        self._validate_request_fields(request)
        self.schema_validator.assert_valid(request, REQUEST_SCHEMA)
        self._validate_design_objective(request["design_objective"])

        sequence = request["parent_sequence"]
        protected = set(request.get("protected_positions", []))
        invalid_positions = sorted(position for position in protected if position > len(sequence))
        if invalid_positions:
            raise ContractError(
                "INVALID_PROTECTED_POSITION",
                [Issue("$.protected_positions", f"positions exceed sequence length: {invalid_positions}")],
            )

        requested_categories = request.get("allowed_modification_categories")
        if requested_categories is None:
            allowed = list(request.get("allowed_modifications", self.modification_types))
        else:
            category_set = set(requested_categories)
            if "allowed_modifications" not in request:
                allowed = [
                    modification_type
                    for modification_type in self.modification_types
                    if modification_metadata(modification_type)["macro_category"] in category_set
                ]
            else:
                allowed = list(request["allowed_modifications"])
                mismatched = [
                    modification_type
                    for modification_type in allowed
                    if modification_metadata(modification_type)["macro_category"] not in category_set
                ]
                if mismatched:
                    raise ContractError(
                        "MODIFICATION_CATEGORY_MISMATCH",
                        [
                            Issue(
                                "$.allowed_modifications",
                                f"types are outside allowed macro categories: {sorted(mismatched)}",
                            )
                        ],
                    )
        budget = request.get("candidate_budget", self.registry["generation"]["default_candidate_budget"])
        effective_categories = list(requested_categories) if requested_categories is not None else list(
            dict.fromkeys(
                modification_metadata(modification_type)["macro_category"]
                for modification_type in allowed
            )
        )
        normalized_request = {
            "parent_sequence": sequence,
            "allowed_modifications": list(allowed),
            "allowed_modification_categories": effective_categories,
            "protected_positions": sorted(protected),
            "candidate_budget": budget,
            "design_objective": {
                **request["design_objective"],
                "objectives": sorted(
                    request["design_objective"]["objectives"],
                    key=lambda item: item["priority"],
                ),
            },
        }

        spaces = self._candidate_spaces(sequence, protected)
        applicable: dict[str, Any] = {}
        for modification_type in allowed:
            options = spaces[modification_type]
            unique_space_size = options["unique_space_size"]
            if unique_space_size == 0:
                continue
            rule = self.registry["modifications"][modification_type]
            taxonomy = modification_metadata(modification_type)
            applicable[modification_type] = {
                **options,
                "deterministic": rule["deterministic"],
                "type_cap": min(unique_space_size, rule["candidate_cap"]),
                "macro_category": taxonomy["macro_category"],
                "normalized_name": taxonomy["normalized_name"],
                "subtype_status": "SELECTED" if taxonomy["selected"] else "CUSTOM",
                "change_properties": list(taxonomy["changes"]),
                "position_scope": taxonomy["position_scope"],
                "objective_relevance_score": self._objective_relevance_score(
                    modification_type,
                    normalized_request["design_objective"]["objectives"],
                ),
            }

        if not applicable:
            raise ContractError(
                "NO_APPLICABLE_MODIFICATION",
                [Issue("$.allowed_modifications", "no requested modification is applicable")],
            )
        if budget < len(applicable):
            raise ContractError(
                "BUDGET_BELOW_REQUIRED_COVERAGE",
                [
                    Issue(
                        "$.candidate_budget",
                        f"budget {budget} is below {len(applicable)} applicable modification types",
                    )
                ],
            )

        effective_capacity = sum(item["type_cap"] for item in applicable.values())
        return {
            "rule_version": self.registry["rule_version"],
            "normalized_request": normalized_request,
            "applicable_modifications": applicable,
            "effective_capacity": effective_capacity,
            "target_candidate_count": min(budget, effective_capacity),
            "space_exhausted": effective_capacity < budget,
        }

    def validate_stage1(self, request: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
        context = self.analyze_request(request)
        self.schema_validator.assert_valid(response, STAGE1_SCHEMA)

        tasks = response["tasks"]
        types = [task["modification_type"] for task in tasks]
        duplicate_types = sorted({item for item in types if types.count(item) > 1})
        issues: list[Issue] = []
        if duplicate_types:
            issues.append(Issue("$.tasks", f"duplicate modification types: {duplicate_types}"))

        expected = set(context["applicable_modifications"])
        actual = set(types)
        if actual != expected:
            issues.append(
                Issue(
                    "$.tasks",
                    f"must cover exactly all applicable types; missing={sorted(expected - actual)}, "
                    f"unexpected={sorted(actual - expected)}",
                )
            )

        quota_sum = 0
        for index, task in enumerate(tasks):
            modification_type = task["modification_type"]
            quota = task["candidate_quota"]
            quota_sum += quota
            if modification_type not in context["applicable_modifications"]:
                continue
            type_cap = context["applicable_modifications"][modification_type]["type_cap"]
            if quota > type_cap:
                issues.append(
                    Issue(f"$.tasks[{index}].candidate_quota", f"quota {quota} exceeds type cap {type_cap}")
                )

        target = context["target_candidate_count"]
        if quota_sum != target:
            issues.append(Issue("$.tasks", f"quota sum must equal target {target}, got {quota_sum}"))
        if issues:
            raise ContractError("RULE_VALIDATION_FAILED", issues)

        order = {name: index for index, name in enumerate(self.modification_types)}
        normalized_tasks = sorted(tasks, key=lambda task: order[task["modification_type"]])
        return {"valid": True, "tasks": normalized_tasks, "context": context}

    def validate_stage2(
        self,
        request: dict[str, Any],
        modification_type: str,
        quota: int,
        response: dict[str, Any],
        existing_accepted: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if modification_type not in STAGE2_SCHEMAS:
            raise ContractError(
                "UNKNOWN_MODIFICATION_TYPE",
                [Issue("$.modification_type", f"unknown type {modification_type!r}")],
            )
        context = self.analyze_request(request)
        if modification_type not in context["applicable_modifications"]:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.modification_type", f"{modification_type} is not applicable")],
            )

        type_cap = context["applicable_modifications"][modification_type]["type_cap"]
        if quota < 1 or quota > type_cap:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.quota", f"quota must be between 1 and {type_cap}")],
            )
        self.schema_validator.assert_valid(response, STAGE2_SCHEMAS[modification_type])

        accepted_total: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, instruction in enumerate(existing_accepted or []):
            try:
                normalized = self._normalize_operation(
                    instruction["operation"], modification_type, context
                )
            except (ContractError, KeyError, TypeError) as exc:
                if isinstance(exc, ContractError):
                    raise
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue(f"$.existing_accepted[{index}]", "invalid accepted instruction")],
                ) from exc
            identity = canonical_json(normalized)
            if identity in seen:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue(f"$.existing_accepted[{index}]", "duplicate normalized operation")],
                )
            seen.add(identity)
            accepted_total.append({"operation": normalized})

        if len(accepted_total) >= quota:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.existing_accepted", "already meets or exceeds the requested quota")],
            )

        accepted: list[dict[str, Any]] = []
        for index, instruction in enumerate(response["instructions"]):
            try:
                normalized = self._normalize_operation(
                    instruction["operation"], modification_type, context
                )
                identity = canonical_json(normalized)
                if identity in seen:
                    raise ContractError(
                        "RULE_VALIDATION_FAILED",
                        [Issue(f"$.instructions[{index}]", "duplicate normalized operation")],
                    )
                seen.add(identity)
                accepted.append({"operation": normalized})
            except ContractError as exc:
                rejected.append({"index": index, **exc.as_dict()})

        remaining_quota = quota - len(accepted_total)
        if len(accepted) > remaining_quota:
            rejected.extend(
                {
                    "index": index,
                    "valid": False,
                    "code": "RULE_VALIDATION_FAILED",
                    "issues": [Issue("$.instructions", "instruction exceeds requested quota").as_dict()],
                }
                for index in range(remaining_quota, len(accepted))
            )
            accepted = accepted[:remaining_quota]

        accepted_total.extend(accepted)

        diversity_issues = self._diversity_issues(
            modification_type, quota, accepted_total, context
        )
        missing_count = max(0, quota - len(accepted_total))
        if diversity_issues:
            missing_count = max(missing_count, 1)

        return {
            "valid": not rejected and not diversity_issues and missing_count == 0,
            "modification_type": modification_type,
            "accepted": accepted,
            "accepted_total": accepted_total,
            "rejected": rejected,
            "diversity_issues": [issue.as_dict() for issue in diversity_issues],
            "missing_count": missing_count,
        }

    def normalize_operation(
        self,
        parent_sequence: str,
        operation: dict[str, Any],
        *,
        protected_positions: list[int] | None = None,
    ) -> dict[str, Any]:
        """Validate one operation without requiring a generation objective."""
        self.schema_validator.assert_valid(operation, OPERATION_SCHEMA)
        modification_type = operation["type"]
        request = {
            "parent_sequence": parent_sequence,
            "allowed_modifications": [modification_type],
            "protected_positions": protected_positions or [],
            "candidate_budget": 1,
            "design_objective": {
                "target_family": "STRUCTURE_VALIDATION",
                "relative_to": "PARENT",
                "objectives": [
                    {
                        "property": "ANTIMICROBIAL_ACTIVITY",
                        "desired_trend": "PRESERVE_OR_IMPROVE",
                        "priority": 1,
                    }
                ],
            },
        }
        context = self.analyze_request(request)
        return self._normalize_operation(operation, modification_type, context)

    def _candidate_spaces(self, sequence: str, protected: set[int]) -> dict[str, dict[str, Any]]:
        positions = range(1, len(sequence) + 1)
        residue_at = lambda position: sequence[position - 1]

        d_rule = self.registry["modifications"]["D_AMINO_ACID_SUBSTITUTION"]
        d_positions = [
            position
            for position in positions
            if position not in protected and residue_at(position) not in d_rule["forbidden_residues"]
        ]
        d_pairs = [list(pair) for pair in itertools.combinations(d_positions, 2)]

        lipid_rule = self.registry["modifications"]["LIPIDATION"]
        lys_positions = [
            position
            for position in positions
            if position not in protected and residue_at(position) == lipid_rule["sidechain_residue"]
        ]
        attachment_sites = [{"kind": "N_TERMINUS"}] + [
            {"kind": "LYS_SIDECHAIN", "position": position} for position in lys_positions
        ]

        disulfide_rule = self.registry["modifications"]["DISULFIDE_BOND"]
        cysteine_positions = [
            position
            for position in positions
            if position not in protected and residue_at(position) == disulfide_rule["endpoint_residue"]
        ]
        cysteine_pairs = [list(pair) for pair in itertools.combinations(cysteine_positions, 2)]

        lactam_rule = self.registry["modifications"]["LACTAM_BRIDGE"]
        amine_positions = [
            position
            for position in positions
            if position not in protected and residue_at(position) in lactam_rule["amine_residues"]
        ]
        carboxyl_positions = [
            position
            for position in positions
            if position not in protected and residue_at(position) in lactam_rule["carboxyl_residues"]
        ]
        lactam_pairs = [
            {"amine_position": amine, "carboxyl_position": carboxyl}
            for amine in amine_positions
            for carboxyl in carboxyl_positions
            if lactam_rule["min_sequence_span"]
            <= abs(amine - carboxyl)
            <= lactam_rule["max_sequence_span"]
        ]

        head_rule = self.registry["modifications"]["HEAD_TO_TAIL_CYCLIZATION"]
        head_to_tail_available = head_rule["min_length"] <= len(sequence) <= head_rule["max_length"]

        n_methyl_rule = self.registry["modifications"]["N_METHYLATION"]
        n_methyl_positions = [
            position
            for position in positions
            if position >= n_methyl_rule["minimum_position"]
            and position not in protected
            and residue_at(position) not in n_methyl_rule["forbidden_residues"]
        ]

        replacement_spaces: dict[str, dict[str, Any]] = {}
        for modification_type in RESIDUE_REPLACEMENT_TYPES:
            replacement_rule = self.registry["modifications"][modification_type]
            legal_positions = [
                position
                for position in positions
                if position not in protected
                and residue_at(position) == replacement_rule["source_residue"]
            ]
            replacement_spaces[modification_type] = {
                "unique_space_size": len(legal_positions),
                "legal_positions": legal_positions,
                "source_residue": replacement_rule["source_residue"],
                "product_residue": replacement_rule["product_residue"],
                "product_stereochemistry": replacement_rule[
                    "product_stereochemistry"
                ],
            }

        staple_rule = self.registry["modifications"]["HYDROCARBON_STAPLE"]
        staple_positions = [
            position
            for position in positions
            if position not in protected
            and residue_at(position) not in staple_rule["forbidden_residues"]
        ]
        staple_pairs = [
            [left, right]
            for left in staple_positions
            for right in staple_positions
            if right - left == staple_rule["sequence_span"]
        ]

        ahx_rule = self.registry["modifications"]["NONCANONICAL_RESIDUE_SUBSTITUTION"]
        ahx_positions = [
            position
            for position in positions
            if position not in protected
            and residue_at(position) in ahx_rule["source_residues"]
        ]

        canonical = {}
        if "CANONICAL_RESIDUE_SUBSTITUTION" in self.modification_types:
            canonical["CANONICAL_RESIDUE_SUBSTITUTION"] = {
                "unique_space_size": (len(sequence) - len(protected)) * 19,
                "legal_positions": [p for p in positions if p not in protected],
                "legal_substitutions": [
                    {"position": p, "from_residue": residue_at(p), "to_residue": aa}
                    for p in positions if p not in protected
                    for aa in self.registry["sequence"]["allowed_residues"] if aa != residue_at(p)
                ],
            }
        return {
            **canonical,
            "C_TERMINAL_AMIDATION": {"unique_space_size": 1, "legal_options": [{}]},
            "N_TERMINAL_ACETYLATION": {"unique_space_size": 1, "legal_options": [{}]},
            "D_AMINO_ACID_SUBSTITUTION": {
                "unique_space_size": len(d_positions) + len(d_pairs),
                "legal_positions": d_positions,
                "legal_position_pairs": d_pairs,
            },
            "LIPIDATION": {
                "unique_space_size": len(attachment_sites) * len(lipid_rule["lipid_ids"]),
                "legal_attachment_sites": attachment_sites,
                "legal_lipid_ids": lipid_rule["lipid_ids"],
            },
            "DISULFIDE_BOND": {
                "unique_space_size": len(cysteine_pairs),
                "legal_cysteine_positions": cysteine_positions,
                "legal_cysteine_pairs": cysteine_pairs,
            },
            "HEAD_TO_TAIL_CYCLIZATION": {
                "unique_space_size": int(head_to_tail_available),
                "legal_options": [{}] if head_to_tail_available else [],
            },
            "LACTAM_BRIDGE": {
                "unique_space_size": len(lactam_pairs),
                "legal_amine_positions": amine_positions,
                "legal_carboxyl_positions": carboxyl_positions,
                "min_sequence_span": lactam_rule["min_sequence_span"],
                "max_sequence_span": lactam_rule["max_sequence_span"],
                "legal_pairs": lactam_pairs,
            },
            "N_METHYLATION": {
                "unique_space_size": len(n_methyl_positions),
                "legal_positions": n_methyl_positions,
                "evidence_confidence": n_methyl_rule["evidence_confidence"],
            },
            **replacement_spaces,
            "HYDROCARBON_STAPLE": {
                "unique_space_size": len(staple_pairs),
                "legal_position_pairs": staple_pairs,
                "legal_staple_ids": staple_rule["staple_ids"],
                "sequence_span": staple_rule["sequence_span"],
            },
            "NONCANONICAL_RESIDUE_SUBSTITUTION": {
                "unique_space_size": len(ahx_positions) * len(ahx_rule["residue_ids"]),
                "legal_positions": ahx_positions,
                "legal_residue_ids": ahx_rule["residue_ids"],
            },
            "PEGYLATION": {
                "unique_space_size": len(self.registry["modifications"]["PEGYLATION"]["peg_ids"]),
                "legal_attachment_sites": [{"kind": "N_TERMINUS"}],
                "legal_peg_ids": self.registry["modifications"]["PEGYLATION"]["peg_ids"],
            },
            "GLYCOSYLATION": {
                "unique_space_size": 1,
                "legal_glycan_ids": self.registry["modifications"]["GLYCOSYLATION"]["glycan_ids"],
            },
            "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION": {
                "unique_space_size": int(
                    len(sequence)
                    >= self.registry["modifications"][
                        "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION"
                    ]["minimum_parent_length"]
                ),
                "legal_template_ids": self.registry["modifications"][
                    "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION"
                ]["template_ids"],
            },
            "BRANCHED_LIPIDATION": {
                "unique_space_size": 1,
                "legal_attachment_sites": [{"kind": "N_TERMINUS"}],
                "legal_scaffold_ids": self.registry["modifications"]["BRANCHED_LIPIDATION"]["scaffold_ids"],
                "legal_lipid_ids": self.registry["modifications"]["BRANCHED_LIPIDATION"]["lipid_ids"],
            },
        }

    def _normalize_operation(
        self,
        operation: dict[str, Any],
        expected_type: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        if operation["type"] != expected_type:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.operation.type", f"expected {expected_type}, got {operation['type']}")],
            )
        options = context["applicable_modifications"][expected_type]
        normalized = dict(operation)

        if expected_type == "CANONICAL_RESIDUE_SUBSTITUTION":
            triple = {key: operation[key] for key in ("position", "from_residue", "to_residue")}
            if triple not in options["legal_substitutions"]:
                raise ContractError("RULE_VALIDATION_FAILED", [Issue("$.operation", "invalid, protected, mismatched or no-op canonical substitution")])
        elif expected_type == "D_AMINO_ACID_SUBSTITUTION":
            normalized["positions"] = sorted(operation["positions"])
            legal_single = set(options["legal_positions"])
            if not set(normalized["positions"]).issubset(legal_single):
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue("$.operation.positions", "contains a Gly, protected, or out-of-range position")],
                )
        elif expected_type == "LIPIDATION":
            if operation["attachment_site"] not in options["legal_attachment_sites"]:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue("$.operation.attachment_site", "attachment site is not legal for this sequence")],
                )
            if operation["lipid_id"] not in options["legal_lipid_ids"]:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue("$.operation.lipid_id", "lipid is not present in the active registry")],
                )
        elif expected_type == "PEGYLATION":
            if operation["peg_id"] not in options["legal_peg_ids"]:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue("$.operation.peg_id", "PEG is not present in the active registry")],
                )
        elif expected_type == "DISULFIDE_BOND":
            normalized["cysteine_positions"] = sorted(operation["cysteine_positions"])
            if normalized["cysteine_positions"] not in options["legal_cysteine_pairs"]:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue("$.operation.cysteine_positions", "positions are not a legal Cys pair")],
                )
        elif expected_type == "LACTAM_BRIDGE":
            pair = {
                "amine_position": operation["amine_position"],
                "carboxyl_position": operation["carboxyl_position"],
            }
            if pair not in options["legal_pairs"]:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue("$.operation", "positions are not a legal Lys-Asp/Glu lactam pair")],
                )
        elif expected_type == "N_METHYLATION" or expected_type in RESIDUE_REPLACEMENT_TYPES:
            if operation["position"] not in options["legal_positions"]:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [
                        Issue(
                            "$.operation.position",
                            "position is protected, out of range, or has an incompatible parent residue",
                        )
                    ],
                )
        elif expected_type == "HYDROCARBON_STAPLE":
            normalized["positions"] = sorted(operation["positions"])
            if normalized["positions"] not in options["legal_position_pairs"]:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue("$.operation.positions", "positions are not a legal i,i+4 staple pair")],
                )
            if operation["staple_id"] not in options["legal_staple_ids"]:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue("$.operation.staple_id", "staple template is not active")],
                )
        elif expected_type == "NONCANONICAL_RESIDUE_SUBSTITUTION":
            if operation["position"] not in options["legal_positions"]:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue("$.operation.position", "position is not legal for the residue template")],
                )
            if operation["residue_id"] not in options["legal_residue_ids"]:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue("$.operation.residue_id", "residue template is not active")],
                )

        return normalized

    def _diversity_issues(
        self,
        modification_type: str,
        quota: int,
        accepted: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> list[Issue]:
        if quota < 2 or len(accepted) < 2:
            return []
        options = context["applicable_modifications"][modification_type]
        issues: list[Issue] = []

        if modification_type == "D_AMINO_ACID_SUBSTITUTION":
            has_single_space = bool(options["legal_positions"])
            has_pair_space = bool(options["legal_position_pairs"])
            lengths = {len(item["operation"]["positions"]) for item in accepted}
            if has_single_space and has_pair_space and lengths != {1, 2}:
                issues.append(Issue("$.instructions", "must cover both single- and double-position D-AA operations"))
        elif modification_type == "LIPIDATION":
            site_kinds = {
                item["operation"]["attachment_site"]["kind"] for item in accepted
            }
            legal_site_kinds = {site["kind"] for site in options["legal_attachment_sites"]}
            if legal_site_kinds == {"N_TERMINUS", "LYS_SIDECHAIN"} and site_kinds != legal_site_kinds:
                issues.append(Issue("$.instructions", "must cover both N-terminal and Lys-sidechain lipidation"))

        return issues

    def _validate_registry_consistency(self) -> None:
        sequence = self.registry["sequence"]
        if sequence["min_length"] > sequence["max_length"]:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.sequence", "min_length cannot exceed max_length")],
            )
        expected_residues = set("ACDEFGHIKLMNPQRSTVWY")
        if set(sequence["allowed_residues"]) != expected_residues:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.sequence.allowed_residues", "must contain exactly the 20 standard residues")],
            )
        generation = self.registry["generation"]
        if generation["default_candidate_budget"] > generation["max_candidate_budget"]:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.generation", "default budget cannot exceed maximum budget")],
            )
        if generation["per_type_candidate_cap"] > generation["max_candidate_budget"]:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.generation", "per-type cap cannot exceed maximum budget")],
            )
        combination = self.registry["combination"]
        hard_cap = combination["hard_max_operations_per_candidate"]
        if combination["default_max_operations_per_candidate"] > hard_cap:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.combination", "default operation cap cannot exceed hard cap")],
            )

        registry_types = self.modification_types
        taxonomy_types = list(MODIFICATION_METADATA)
        if registry_types != taxonomy_types:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.modification_taxonomy", "taxonomy and modification registry order differ")],
            )
        taxonomy_categories = set(TAXONOMY["macro_categories"])
        invalid_taxonomy_categories = sorted(
            metadata["macro_category"]
            for metadata in MODIFICATION_METADATA.values()
            if metadata["macro_category"] not in taxonomy_categories
        )
        if invalid_taxonomy_categories:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.modification_taxonomy", f"unknown macro categories: {invalid_taxonomy_categories}")],
            )
        request_schema = load_json(REQUEST_SCHEMA)
        request_categories = request_schema["properties"]["allowed_modification_categories"]["items"]["enum"]
        if request_categories != TAXONOMY["macro_categories"]:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.modification_taxonomy", "request category enum and taxonomy differ")],
            )
        request_types = request_schema["properties"]["allowed_modifications"]["items"]["enum"]
        stage1_schema = load_json(STAGE1_SCHEMA)
        stage1_types = stage1_schema["properties"]["tasks"]["items"]["properties"][
            "modification_type"
        ]["enum"]
        if registry_types != request_types or registry_types != stage1_types:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.modifications", "registry, request Schema, and Stage 1 enums differ")],
            )
        if set(registry_types) != set(STAGE2_SCHEMAS):
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.modifications", "registry and Stage 2 Schema mappings differ")],
            )
        if sequence["pattern"] != request_schema["properties"]["parent_sequence"]["pattern"]:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.sequence.pattern", "registry and request Schema patterns differ")],
            )
        request_budget_max = request_schema["properties"]["candidate_budget"]["maximum"]
        stage1_quota_max = stage1_schema["properties"]["tasks"]["items"]["properties"][
            "candidate_quota"
        ]["maximum"]
        operation_position_max = load_json(OPERATION_SCHEMA)["$defs"][
            "position"
        ]["maximum"]
        if request_budget_max != generation["max_candidate_budget"]:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.generation.max_candidate_budget", "registry and request Schema maxima differ")],
            )
        if stage1_quota_max != generation["per_type_candidate_cap"]:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.generation.per_type_candidate_cap", "registry and Stage 1 maxima differ")],
            )
        if operation_position_max != sequence["max_length"]:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.sequence.max_length", "registry and operation position maxima differ")],
            )

        for modification_type, rule in self.registry["modifications"].items():
            if rule["max_instances_per_candidate"] > hard_cap:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [
                        Issue(
                            f"$.modifications.{modification_type}.max_instances_per_candidate",
                            "per-type instance cap cannot exceed combination hard cap",
                        )
                    ],
                )
            try:
                operation_schema, _ = self.schema_validator._resolve_ref(
                    rule["operation_ref"], self.registry_path
                )
                schema_type = operation_schema["properties"]["type"]["const"]
            except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [Issue(f"$.modifications.{modification_type}.operation_ref", str(exc))],
                ) from exc
            if schema_type != modification_type:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [
                        Issue(
                            f"$.modifications.{modification_type}.operation_ref",
                            f"points to operation type {schema_type}",
                        )
                    ],
                )
            stage2_schema = load_json(STAGE2_SCHEMAS[modification_type])
            stage2_max = stage2_schema["properties"]["instructions"]["maxItems"]
            if stage2_max != rule["candidate_cap"]:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [
                        Issue(
                            f"$.modifications.{modification_type}.candidate_cap",
                            f"registry cap {rule['candidate_cap']} differs from Stage 2 maxItems {stage2_max}",
                        )
                    ],
                )

        lipid_ids = self.registry["modifications"]["LIPIDATION"]["lipid_ids"]
        operation_schema = load_json(OPERATION_SCHEMA)
        schema_lipids = operation_schema["$defs"]["lipidId"]["enum"]
        if lipid_ids != schema_lipids:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.modifications.LIPIDATION.lipid_ids", "registry and operation Schema enums differ")],
            )
        peg_ids = self.registry["modifications"]["PEGYLATION"]["peg_ids"]
        peg_schema = operation_schema["$defs"]["pegylation"]["properties"]["peg_id"]
        schema_pegs = peg_schema["enum"] if "enum" in peg_schema else [peg_schema["const"]]
        if peg_ids != schema_pegs:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [Issue("$.modifications.PEGYLATION.peg_ids", "registry and operation Schema enums differ")],
            )

        objective_properties = request_schema["$defs"]["propertyObjective"]["properties"][
            "property"
        ]["enum"]
        relevance = self.registry["objective_relevance"]
        relevance_properties = [key for key in relevance if key != "score_semantics"]
        if objective_properties != relevance_properties:
            raise ContractError(
                "RULE_VALIDATION_FAILED",
                [
                    Issue(
                        "$.objective_relevance",
                        "registry relevance properties and request Schema enums differ",
                    )
                ],
            )
        for property_name in objective_properties:
            score_types = list(relevance[property_name])
            if score_types != registry_types:
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [
                        Issue(
                            f"$.objective_relevance.{property_name}",
                            "relevance score types and modification registry order differ",
                        )
                    ],
                )
            if not any(relevance[property_name].values()):
                raise ContractError(
                    "RULE_VALIDATION_FAILED",
                    [
                        Issue(
                            f"$.objective_relevance.{property_name}",
                            "at least one modification type must have positive relevance",
                        )
                    ],
                )

    def _validate_request_fields(self, request: dict[str, Any]) -> None:
        sequence = request.get("parent_sequence")
        sequence_rules = self.registry["sequence"]
        if isinstance(sequence, str):
            if not sequence_rules["min_length"] <= len(sequence) <= sequence_rules["max_length"]:
                raise ContractError(
                    "INVALID_SEQUENCE_LENGTH",
                    [
                        Issue(
                            "$.parent_sequence",
                            f"length must be {sequence_rules['min_length']}-{sequence_rules['max_length']}",
                        )
                    ],
                )
            if re.fullmatch(sequence_rules["pattern"], sequence) is None:
                raise ContractError(
                    "INVALID_SEQUENCE_CHARACTER",
                    [Issue("$.parent_sequence", "contains lowercase, whitespace, or unsupported residues")],
                )

        if "allowed_modifications" in request and request["allowed_modifications"] == []:
            raise ContractError(
                "EMPTY_ALLOWED_MODIFICATIONS",
                [Issue("$.allowed_modifications", "empty allowlist is not permitted")],
            )
        if (
            "allowed_modification_categories" in request
            and request["allowed_modification_categories"] == []
        ):
            raise ContractError(
                "EMPTY_ALLOWED_MODIFICATION_CATEGORIES",
                [
                    Issue(
                        "$.allowed_modification_categories",
                        "empty macro-category allowlist is not permitted",
                    )
                ],
            )
        allowed = request.get("allowed_modifications")
        if isinstance(allowed, list):
            unknown = sorted(
                item for item in allowed if isinstance(item, str) and item not in self.modification_types
            )
            if unknown:
                raise ContractError(
                    "UNKNOWN_MODIFICATION_TYPE",
                    [Issue("$.allowed_modifications", f"unknown modification types: {unknown}")],
                )

        protected = request.get("protected_positions")
        if isinstance(protected, list) and isinstance(sequence, str):
            invalid = sorted(
                position
                for position in protected
                if isinstance(position, int)
                and not isinstance(position, bool)
                and not 1 <= position <= len(sequence)
            )
            if invalid:
                raise ContractError(
                    "INVALID_PROTECTED_POSITION",
                    [Issue("$.protected_positions", f"positions outside sequence: {invalid}")],
                )

        budget = request.get("candidate_budget")
        max_budget = self.registry["generation"]["max_candidate_budget"]
        if budget is not None and (
            not isinstance(budget, int) or isinstance(budget, bool) or not 1 <= budget <= max_budget
        ):
            raise ContractError(
                "INVALID_CANDIDATE_BUDGET",
                [Issue("$.candidate_budget", f"must be an integer between 1 and {max_budget}")],
            )

    @staticmethod
    def _validate_design_objective(design_objective: dict[str, Any]) -> None:
        objectives = design_objective["objectives"]
        properties = [item["property"] for item in objectives]
        duplicate_properties = sorted(
            {property_name for property_name in properties if properties.count(property_name) > 1}
        )
        priorities = [item["priority"] for item in objectives]
        expected_priorities = list(range(1, len(objectives) + 1))
        issues: list[Issue] = []
        if duplicate_properties:
            issues.append(
                Issue(
                    "$.design_objective.objectives",
                    f"properties must be unique; duplicates: {duplicate_properties}",
                )
            )
        if sorted(priorities) != expected_priorities:
            issues.append(
                Issue(
                    "$.design_objective.objectives",
                    f"priorities must be unique contiguous ranks {expected_priorities}",
                )
            )
        if issues:
            raise ContractError("INVALID_DESIGN_OBJECTIVE", issues)

    def _objective_relevance_score(
        self,
        modification_type: str,
        objectives: list[dict[str, Any]],
    ) -> int:
        objective_count = len(objectives)
        relevance = self.registry["objective_relevance"]
        return sum(
            (objective_count - objective["priority"] + 1)
            * relevance[objective["property"]][modification_type]
            for objective in objectives
        )


def _read_instance(path: str) -> Any:
    return load_json(Path(path))


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("validate-registry")

    schema_parser = subparsers.add_parser("validate-schema")
    schema_parser.add_argument("schema", type=Path)
    schema_parser.add_argument("instance", type=Path)

    request_parser = subparsers.add_parser("analyze-request")
    request_parser.add_argument("request", type=Path)

    stage1_parser = subparsers.add_parser("validate-stage1")
    stage1_parser.add_argument("request", type=Path)
    stage1_parser.add_argument("response", type=Path)

    stage2_parser = subparsers.add_parser("validate-stage2")
    stage2_parser.add_argument("request", type=Path)
    stage2_parser.add_argument("modification_type", choices=sorted(STAGE2_SCHEMAS))
    stage2_parser.add_argument("response", type=Path)
    stage2_parser.add_argument("--quota", type=int, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validator = GenerationRuleValidator(args.registry)
        if args.command == "validate-registry":
            result = {
                "valid": True,
                "registry": str(args.registry),
                "rule_version": validator.registry["rule_version"],
            }
        elif args.command == "validate-schema":
            validator.schema_validator.assert_valid(load_json(args.instance), args.schema)
            result = {"valid": True, "schema": str(args.schema), "instance": str(args.instance)}
        elif args.command == "analyze-request":
            result = {"valid": True, **validator.analyze_request(_read_instance(str(args.request)))}
        elif args.command == "validate-stage1":
            result = validator.validate_stage1(
                _read_instance(str(args.request)), _read_instance(str(args.response))
            )
        else:
            result = validator.validate_stage2(
                _read_instance(str(args.request)),
                args.modification_type,
                args.quota,
                _read_instance(str(args.response)),
            )
        _print_json(result)
        return 0
    except (ContractError, OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        if isinstance(exc, ContractError):
            _print_json(exc.as_dict())
        else:
            _print_json({"valid": False, "code": "VALIDATOR_ERROR", "message": str(exc)})
        return 1


if __name__ == "__main__":
    sys.exit(main())
