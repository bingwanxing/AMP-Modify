"""Deterministically expand caller-screened AMP candidates by one operation."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from generation.renderer import render_combined_display_sequence
from generation.validator import (
    ContractError,
    GenerationRuleValidator,
    LocalSchemaValidator,
    ASSETS_ROOT,
    canonical_json,
)


OUTPUT_SCHEMA = ASSETS_ROOT / "schemas" / "combination-response.schema.json"

RESIDUE_REPLACEMENT_TYPES = {
    "ORNITHINE",
    "D_ORNITHINE",
    "DIAMINOBUTYRIC_ACID",
    "D_DIAMINOBUTYRIC_ACID",
    "DIAMINOPROPIONIC_ACID",
    "NORLEUCINE",
    "CANONICAL_RESIDUE_SUBSTITUTION",
}


class CombinationValidationError(ValueError):
    """A stable combination-rule failure with an optional chemical site."""

    def __init__(self, code: str, message: str, *, site: str | None = None):
        super().__init__(message)
        self.code = code
        self.site = site


def candidate_id(
    parent_sequence: str,
    identity: Any,
    *,
    parent_structure_key: str | None = None,
) -> str:
    chemical_parent = (
        f"parent_structure_key:{parent_structure_key}\n"
        if parent_structure_key is not None
        else ""
    )
    return hashlib.sha256(
        f"{parent_sequence}\n{chemical_parent}{canonical_json(identity)}".encode("ascii")
    ).hexdigest()


def operation_sort_key(
    validator: GenerationRuleValidator,
    operation: dict[str, Any],
) -> tuple[int, str]:
    order = {name: index for index, name in enumerate(validator.modification_types)}
    return order[operation["type"]], canonical_json(operation)


def _operation_sites(
    parent_sequence: str,
    operation: dict[str, Any],
) -> tuple[str, ...]:
    modification_type = operation["type"]
    if modification_type == "C_TERMINAL_AMIDATION":
        return ("C_TERMINAL_CARBOXYL",)
    if modification_type == "N_TERMINAL_ACETYLATION":
        return ("N_TERMINAL_AMINE",)
    if modification_type == "D_AMINO_ACID_SUBSTITUTION":
        return tuple(
            f"ALPHA_STEREOCENTER:{position}" for position in operation["positions"]
        )
    if modification_type == "LIPIDATION":
        site = operation["attachment_site"]
        if site["kind"] == "N_TERMINUS":
            return ("N_TERMINAL_AMINE",)
        return (f"SIDECHAIN_AMINE:{site['position']}",)
    if modification_type == "DISULFIDE_BOND":
        return tuple(
            f"CYS_THIOL:{position}" for position in operation["cysteine_positions"]
        )
    if modification_type == "HEAD_TO_TAIL_CYCLIZATION":
        return ("N_TERMINAL_AMINE", "C_TERMINAL_CARBOXYL")
    if modification_type == "LACTAM_BRIDGE":
        return (
            f"SIDECHAIN_AMINE:{operation['amine_position']}",
            f"SIDECHAIN_CARBOXYL:{operation['carboxyl_position']}",
        )
    if modification_type == "N_METHYLATION":
        return (f"BACKBONE_N:{operation['position']}",)
    if modification_type in RESIDUE_REPLACEMENT_TYPES:
        position = operation["position"]
        sites = [
            f"SIDECHAIN_IDENTITY:{position}",
        ]
        if parent_sequence[position - 1] == "K":
            sites.append(f"SIDECHAIN_AMINE:{position}")
        sites.append(f"ALPHA_STEREOCENTER:{position}")
        return tuple(sites)
    if modification_type == "HYDROCARBON_STAPLE":
        return tuple(
            site
            for position in operation["positions"]
            for site in (
                f"SIDECHAIN_IDENTITY:{position}",
                f"ALPHA_STEREOCENTER:{position}",
            )
        )
    if modification_type == "NONCANONICAL_RESIDUE_SUBSTITUTION":
        position = operation["position"]
        return (
            f"BACKBONE_SEGMENT:{position}",
            f"SIDECHAIN_IDENTITY:{position}",
            f"ALPHA_STEREOCENTER:{position}",
        )
    if modification_type in {"PEGYLATION", "GLYCOSYLATION", "BRANCHED_LIPIDATION"}:
        return ("N_TERMINAL_AMINE",)
    if modification_type == "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION":
        return ("N_TERMINAL_AMINE", "C_TERMINAL_CARBOXYL")
    raise CombinationValidationError(
        "UNSUPPORTED_MODIFICATION_TYPE",
        f"unsupported operation type: {modification_type}",
    )


def normalize_operations(
    validator: GenerationRuleValidator,
    parent_sequence: str,
    operations: list[dict[str, Any]],
    *,
    min_operations: int = 1,
    max_operations: int | None = None,
) -> list[dict[str, Any]]:
    """Normalize, sort, and preflight a complete operation set."""
    hard_cap = validator.registry["combination"][
        "hard_max_operations_per_candidate"
    ]
    effective_max = hard_cap if max_operations is None else max_operations
    if not min_operations <= len(operations) <= effective_max:
        raise CombinationValidationError(
            "COMBINATION_OPERATION_COUNT_INVALID",
            f"operation count must be between {min_operations} and {effective_max}",
        )
    try:
        normalized = [
            validator.normalize_operation(parent_sequence, operation)
            for operation in operations
        ]
    except ContractError as exc:
        raise CombinationValidationError(
            "INVALID_MODIFICATION_OPERATION", str(exc)
        ) from exc
    normalized.sort(key=lambda operation: operation_sort_key(validator, operation))

    type_counts = Counter(operation["type"] for operation in normalized)
    for modification_type, count in type_counts.items():
        limit = validator.registry["modifications"][modification_type][
            "max_instances_per_candidate"
        ]
        if count > limit:
            raise CombinationValidationError(
                "MODIFICATION_INSTANCE_LIMIT_EXCEEDED",
                f"{modification_type} has {count} instances but its limit is {limit}",
            )

    claimed_by: dict[str, int] = {}
    for index, operation in enumerate(normalized):
        for site in _operation_sites(parent_sequence, operation):
            previous = claimed_by.get(site)
            if previous is not None:
                raise CombinationValidationError(
                    "CHEMICAL_SITE_CONFLICT",
                    f"operations {previous} and {index} claim chemical site {site}",
                    site=site,
                )
            claimed_by[site] = index
    return normalized


def normalize_combination(
    validator: GenerationRuleValidator,
    parent_sequence: str,
    operations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Backward-compatible name for normalizing a multi-operation candidate."""
    return normalize_operations(
        validator,
        parent_sequence,
        operations,
        min_operations=2,
    )


def operation_semantic_fingerprint(operations: list[dict[str, Any]]) -> str:
    """Collapse D-AA grouping while preserving every other operation."""
    d_positions: set[int] = set()
    non_d_operations: list[dict[str, Any]] = []
    for operation in operations:
        if operation["type"] == "D_AMINO_ACID_SUBSTITUTION":
            d_positions.update(operation["positions"])
        else:
            non_d_operations.append(operation)
    identity: dict[str, Any] = {"operations": non_d_operations}
    if d_positions:
        identity["d_amino_acid_positions"] = sorted(d_positions)
    return canonical_json(identity)


class ScreenedCandidateCombiner:
    def __init__(self, validator: GenerationRuleValidator | None = None) -> None:
        self.validator = validator or GenerationRuleValidator()

    def combine_document(
        self,
        document: dict[str, Any],
        *,
        input_path: Path,
        max_combinations_per_parent: int | None = None,
        target_operation_count: int = 2,
        max_operations_per_candidate: int | None = None,
    ) -> dict[str, Any]:
        if target_operation_count != 2:
            raise ValueError("combine-selected target_operation_count must be 2")
        singles = self._load_singles(document)
        return self._extend_candidates(
            seeds=[self._single_as_seed(item) for item in singles],
            singles=singles,
            input_path=input_path,
            singles_path=input_path,
            target_operation_count=2,
            max_combinations_per_parent=max_combinations_per_parent,
            max_operations_per_candidate=max_operations_per_candidate,
            pair_mode=True,
        )

    def extend_document(
        self,
        seed_document: dict[str, Any],
        singles_document: dict[str, Any],
        *,
        input_path: Path,
        singles_path: Path,
        target_operation_count: int,
        max_combinations_per_parent: int | None = None,
        max_operations_per_candidate: int | None = None,
    ) -> dict[str, Any]:
        seeds = self._load_seeds(seed_document)
        singles = self._load_singles(singles_document)
        return self._extend_candidates(
            seeds=seeds,
            singles=singles,
            input_path=input_path,
            singles_path=singles_path,
            target_operation_count=target_operation_count,
            max_combinations_per_parent=max_combinations_per_parent,
            max_operations_per_candidate=max_operations_per_candidate,
            pair_mode=False,
        )

    def _resolve_limits(
        self,
        target_operation_count: int,
        max_combinations_per_parent: int | None,
        max_operations_per_candidate: int | None,
    ) -> tuple[int, int]:
        rules = self.validator.registry["combination"]
        hard_cap = rules["hard_max_operations_per_candidate"]
        default_cap = rules["default_max_operations_per_candidate"]
        operation_cap = (
            default_cap
            if max_operations_per_candidate is None
            else max_operations_per_candidate
        )
        if not 2 <= operation_cap <= hard_cap:
            raise ValueError(
                f"max_operations_per_candidate must be between 2 and {hard_cap}"
            )
        if not 2 <= target_operation_count <= operation_cap:
            if target_operation_count > default_cap and max_operations_per_candidate is None:
                raise ValueError(
                    "target_operation_count exceeds the default cap; pass "
                    "--max-operations-per-candidate explicitly"
                )
            raise ValueError(
                f"target_operation_count must be between 2 and {operation_cap}"
            )
        candidate_limit = (
            rules["default_max_candidates_per_parent_per_level"]
            if max_combinations_per_parent is None
            else max_combinations_per_parent
        )
        if candidate_limit < 1:
            raise ValueError("max_combinations_per_parent must be a positive integer")
        return operation_cap, candidate_limit

    def _extend_candidates(
        self,
        *,
        seeds: list[dict[str, Any]],
        singles: list[dict[str, Any]],
        input_path: Path,
        singles_path: Path,
        target_operation_count: int,
        max_combinations_per_parent: int | None,
        max_operations_per_candidate: int | None,
        pair_mode: bool,
    ) -> dict[str, Any]:
        operation_cap, candidate_limit = self._resolve_limits(
            target_operation_count,
            max_combinations_per_parent,
            max_operations_per_candidate,
        )
        seed_depths = {len(seed["operations"]) for seed in seeds}
        expected_seed_depth = target_operation_count - 1
        if seed_depths and seed_depths != {expected_seed_depth}:
            raise ValueError(
                "seed input must have one uniform depth equal to "
                f"target_operation_count - 1 ({expected_seed_depth})"
            )

        seeds_by_parent = self._group_by_parent(seeds)
        singles_by_parent = self._group_by_parent(singles)
        rejection_counts: Counter[str] = Counter()
        evaluated = 0
        compatible = 0
        truncated_parents: list[str] = []
        output: list[dict[str, Any]] = []
        seen_semantics: set[str] = set()

        for parent_sequence in sorted(seeds_by_parent):
            generated_for_parent = 0
            stop_parent = False
            parent_seeds = sorted(
                seeds_by_parent[parent_sequence],
                key=lambda item: (canonical_json(item["operations"]), item["candidate_id"]),
            )
            parent_singles = sorted(
                singles_by_parent.get(parent_sequence, []),
                key=lambda item: (
                    operation_sort_key(self.validator, item["operation"]),
                    item["candidate_id"],
                ),
            )
            for seed in parent_seeds:
                for single in parent_singles:
                    if pair_mode and single["candidate_id"] <= seed["candidate_id"]:
                        continue
                    if single["candidate_id"] in seed["source_candidate_ids"]:
                        continue
                    evaluated += 1
                    try:
                        operations = normalize_operations(
                            self.validator,
                            parent_sequence,
                            [*seed["operations"], single["operation"]],
                            min_operations=target_operation_count,
                            max_operations=operation_cap,
                        )
                    except CombinationValidationError as exc:
                        rejection_counts[exc.code] += 1
                        continue
                    compatible += 1
                    semantic_key = (
                        f"{parent_sequence}\n{operation_semantic_fingerprint(operations)}"
                    )
                    if semantic_key in seen_semantics:
                        rejection_counts["SEMANTIC_DUPLICATE"] += 1
                        continue
                    if generated_for_parent >= candidate_limit:
                        truncated_parents.append(parent_sequence)
                        stop_parent = True
                        break
                    seen_semantics.add(semantic_key)
                    source_by_operation = list(
                        zip(seed["operations"], seed["source_candidate_ids"])
                    )
                    source_by_operation.append(
                        (single["operation"], single["candidate_id"])
                    )
                    source_by_operation.sort(
                        key=lambda item: operation_sort_key(self.validator, item[0])
                    )
                    identity_id = candidate_id(parent_sequence, operations)
                    output.append(
                        {
                            "candidate_id": identity_id,
                            "parent_sequence": parent_sequence,
                            "operations": operations,
                            "source_candidate_ids": [
                                source_id for _, source_id in source_by_operation
                            ],
                            "operation_count": len(operations),
                            "distinct_modification_type_count": len(
                                {operation["type"] for operation in operations}
                            ),
                            "combination_depth": target_operation_count,
                            "display_sequence": render_combined_display_sequence(
                                parent_sequence, operations
                            ),
                        }
                    )
                    generated_for_parent += 1
                if stop_parent:
                    break

        output.sort(
            key=lambda item: (
                item["parent_sequence"],
                canonical_json(item["operations"]),
                item["candidate_id"],
            )
        )
        if not output:
            status = "NO_COMPATIBLE_COMBINATIONS"
        elif truncated_parents:
            status = "LIMIT_REACHED"
        else:
            status = "SUCCESS"
        result = {
            "schema_version": "2.0",
            "status": status,
            "source": {
                "input_path": str(input_path.resolve()),
                "singles_input_path": str(singles_path.resolve()),
                "selection_policy": "CALLER_SUPPLIED_SCREENED_CANDIDATES",
            },
            "summary": {
                "seed_candidate_count": len(seeds),
                "selected_single_count": len(singles),
                "parent_sequence_count": len(seeds_by_parent),
                "target_operation_count": target_operation_count,
                "evaluated_expansion_count": evaluated,
                "rejection_counts": dict(sorted(rejection_counts.items())),
                "compatible_expansion_count": compatible,
                "generated_count": len(output),
                "truncated_parent_count": len(set(truncated_parents)),
                "max_combinations_per_parent": candidate_limit,
                "max_operations_per_candidate": operation_cap,
            },
            "candidates": output,
        }
        LocalSchemaValidator().assert_valid(result, OUTPUT_SCHEMA)
        return result

    def _load_singles(self, document: dict[str, Any]) -> list[dict[str, Any]]:
        raw_candidates, root_parent = self._candidate_array(document)
        singles: list[dict[str, Any]] = []
        for index, candidate in enumerate(raw_candidates):
            if "operations" in candidate or "operation" not in candidate:
                raise ValueError(
                    f"candidate at index {index} is not a single-modification candidate"
                )
            parent_sequence = candidate.get("parent_sequence", root_parent)
            if not isinstance(parent_sequence, str):
                raise ValueError(f"candidate at index {index} has no parent_sequence")
            operation = self.validator.normalize_operation(
                parent_sequence, candidate["operation"]
            )
            expected_id = candidate_id(parent_sequence, operation)
            if candidate.get("candidate_id") != expected_id:
                raise ValueError(f"candidate at index {index} has an invalid candidate_id")
            singles.append(
                {
                    "candidate_id": expected_id,
                    "parent_sequence": parent_sequence,
                    "operation": operation,
                }
            )
        return singles

    def _load_seeds(self, document: dict[str, Any]) -> list[dict[str, Any]]:
        raw_candidates, root_parent = self._candidate_array(document)
        seeds: list[dict[str, Any]] = []
        depths: set[int] = set()
        for index, candidate in enumerate(raw_candidates):
            operations = candidate.get("operations")
            if not isinstance(operations, list):
                raise ValueError(f"seed candidate at index {index} has no operations array")
            parent_sequence = candidate.get("parent_sequence", root_parent)
            if not isinstance(parent_sequence, str):
                raise ValueError(f"seed candidate at index {index} has no parent_sequence")
            source_ids = candidate.get("source_candidate_ids")
            if (
                not isinstance(source_ids, list)
                or len(source_ids) != len(operations)
                or not all(isinstance(value, str) for value in source_ids)
            ):
                raise ValueError(
                    f"seed candidate at index {index} has invalid source_candidate_ids"
                )
            try:
                normalized_in_input_order = [
                    self.validator.normalize_operation(parent_sequence, operation)
                    for operation in operations
                ]
            except ContractError as exc:
                raise ValueError(
                    f"seed candidate at index {index} has an invalid operation: {exc}"
                ) from exc
            operation_sources = list(zip(normalized_in_input_order, source_ids))
            operation_sources.sort(
                key=lambda item: operation_sort_key(self.validator, item[0])
            )
            normalized = normalize_operations(
                self.validator, parent_sequence, operations, min_operations=2
            )
            expected_id = candidate_id(parent_sequence, normalized)
            if candidate.get("candidate_id") != expected_id:
                raise ValueError(f"seed candidate at index {index} has an invalid candidate_id")
            depth = candidate.get("combination_depth", len(normalized))
            if depth != len(normalized):
                raise ValueError(
                    f"seed candidate at index {index} has inconsistent combination_depth"
                )
            if candidate.get("operation_count", len(normalized)) != len(normalized):
                raise ValueError(
                    f"seed candidate at index {index} has inconsistent operation_count"
                )
            distinct_count = len({operation["type"] for operation in normalized})
            if candidate.get("distinct_modification_type_count", distinct_count) != distinct_count:
                raise ValueError(
                    "seed candidate at index "
                    f"{index} has inconsistent distinct_modification_type_count"
                )
            depths.add(depth)
            seeds.append(
                {
                    "candidate_id": expected_id,
                    "parent_sequence": parent_sequence,
                    "operations": normalized,
                    "source_candidate_ids": [
                        source_id for _, source_id in operation_sources
                    ],
                }
            )
        if len(depths) > 1:
            raise ValueError("seed input mixes combination depths")
        return seeds

    @staticmethod
    def _candidate_array(
        document: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], Any]:
        raw_candidates = document.get("candidates")
        if not isinstance(raw_candidates, list):
            raise ValueError("input JSON must contain a candidates array")
        for index, candidate in enumerate(raw_candidates):
            if not isinstance(candidate, dict):
                raise ValueError(f"candidate at index {index} must be an object")
        return raw_candidates, document.get("parent_sequence")

    @staticmethod
    def _single_as_seed(single: dict[str, Any]) -> dict[str, Any]:
        return {
            "candidate_id": single["candidate_id"],
            "parent_sequence": single["parent_sequence"],
            "operations": [single["operation"]],
            "source_candidate_ids": [single["candidate_id"]],
        }

    @staticmethod
    def _group_by_parent(
        candidates: Iterable[dict[str, Any]],
    ) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for candidate in candidates:
            grouped.setdefault(candidate["parent_sequence"], []).append(candidate)
        return grouped
