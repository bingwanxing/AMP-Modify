"""Shared AMP-modification catalog and deterministic strategy compiler.

The agent stores only normalized operations from ``generation``.  This keeps
the Planner, matched-pair retrieval, structural compiler, and frozen screening
service on one chemical contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from generation.modification_events import MODIFICATION_METADATA, TAXONOMY
from generation.validator import ASSETS_ROOT, ROOT, ContractError, GenerationRuleValidator


ALL_EXECUTABLE_MODIFICATIONS = "ALL_EXECUTABLE_MODIFICATIONS"
ALL_SCREENING_MODIFICATIONS = "ALL_SCREENING_MODIFICATIONS"
COMBINED_MODIFICATION = "COMBINED_MODIFICATION"
REGION_NAMES = frozenset(
    {
        "ALL",
        "N_TERMINUS",
        "C_TERMINUS",
        "N_TERMINAL_HALF",
        "C_TERMINAL_HALF",
        "MIDDLE",
        "INTERNAL",
    }
)
PROPERTY_NAMES = {
    "antimicrobial_activity": "ANTIMICROBIAL_ACTIVITY",
    "activity": "ANTIMICROBIAL_ACTIVITY",
    "mic_activity": "ANTIMICROBIAL_ACTIVITY",
    "target_selectivity": "TARGET_SELECTIVITY",
    "hemolysis": "HEMOLYTIC_SAFETY",
    "hemolytic_safety": "HEMOLYTIC_SAFETY",
    "cytotoxicity": "HOST_CELL_SAFETY",
    "host_cell_safety": "HOST_CELL_SAFETY",
    "protease_stability": "PROTEASE_STABILITY",
    "solubility": "SOLUBILITY",
    "aggregation_resistance": "AGGREGATION_RESISTANCE",
}

# ``generation`` owns operations that can be constructed from a parent peptide.
_SCREENING_ONLY_METADATA: dict[str, dict[str, Any]] = {}
_NORMALIZED_TO_OPERATION = {
    str(metadata["normalized_name"]): operation_type
    for operation_type, metadata in MODIFICATION_METADATA.items()
}
_SCREENING_METADATA_BY_NAME: dict[str, Mapping[str, Any]] = {
    str(metadata["normalized_name"]): metadata for metadata in MODIFICATION_METADATA.values()
} | _SCREENING_ONLY_METADATA
_SCREENING_MACRO_CATEGORIES = (*TAXONOMY["macro_categories"], COMBINED_MODIFICATION)


class ModificationSpaceError(ValueError):
    """Raised when an agent constraint cannot be compiled to an operation space."""


def operation_types() -> tuple[str, ...]:
    return tuple(MODIFICATION_METADATA)


def macro_categories() -> tuple[str, ...]:
    """All Jiayifilter macro categories, including the composite marker."""

    return _SCREENING_MACRO_CATEGORIES


def screening_types() -> tuple[str, ...]:
    """The 17 selected Jiayifilter names in stable catalog order.

    ``D_AMINO_ACID`` is intentionally the event-facing name; its executable
    operation is ``D_AMINO_ACID_SUBSTITUTION``.
    """

    return tuple(
        dict.fromkeys(
            [
                *(str(metadata["normalized_name"]) for metadata in MODIFICATION_METADATA.values()),
                *_SCREENING_ONLY_METADATA,
            ]
        )
    )


def event_name_for_operation(operation_type: str) -> str:
    try:
        return str(MODIFICATION_METADATA[operation_type]["normalized_name"])
    except KeyError as exc:
        raise ModificationSpaceError(f"unknown executable operation type: {operation_type}") from exc


def expand_screening_terms(values: Sequence[str]) -> tuple[str, ...]:
    """Expand constraints to selected Jiayifilter event names, not operations."""

    requested = _requested_terms(values)
    if not requested:
        return screening_types()
    allowed: set[str] = set()
    if ALL_SCREENING_MODIFICATIONS in requested:
        allowed.update(screening_types())
    for event_name, metadata in _SCREENING_METADATA_BY_NAME.items():
        operation_type = _NORMALIZED_TO_OPERATION.get(event_name)
        if (
            event_name in requested
            or operation_type in requested
            or metadata["macro_category"] in requested
            or (ALL_EXECUTABLE_MODIFICATIONS in requested and operation_type is not None)
        ):
            allowed.add(event_name)
    return tuple(item for item in screening_types() if item in allowed)


def canonical_term(value: str) -> str:
    if not isinstance(value, str):
        raise ModificationSpaceError("modification constraint terms must be strings")
    return value.strip().upper().replace(" ", "_").replace("-", "_")


def _requested_terms(values: Sequence[str]) -> set[str]:
    requested = {canonical_term(value) for value in values}
    valid = (
        set(operation_types())
        | set(screening_types())
        | set(macro_categories())
        | {ALL_EXECUTABLE_MODIFICATIONS, ALL_SCREENING_MODIFICATIONS}
    )
    unknown = sorted(requested - valid)
    if unknown:
        raise ModificationSpaceError(
            "unknown modification constraint terms: "
            f"{unknown}; use an executable operation, a selected Jiayifilter name, "
            "a macro category, or an ALL_* catalog selector"
        )
    return requested


def validate_modification_terms(values: Sequence[str]) -> tuple[str, ...]:
    """Validate and canonicalize task/strategy catalog terms without expansion."""

    _requested_terms(values)
    return tuple(canonical_term(value) for value in values)


def expand_modification_terms(values: Sequence[str]) -> tuple[str, ...]:
    """Expand catalog terms into operations that can be generated automatically.

    Event-only selected types remain valid constraints, but deliberately expand
    to no operation because the Agent needs a caller-supplied full structure to
    screen them.
    """

    requested = _requested_terms(values)
    if not requested:
        return operation_types()
    allowed: set[str] = set()
    if {ALL_EXECUTABLE_MODIFICATIONS, ALL_SCREENING_MODIFICATIONS} & requested:
        allowed.update(operation_types())
    for modification_type, metadata in MODIFICATION_METADATA.items():
        if (
            modification_type in requested
            or (
                metadata["normalized_name"] in requested
                and metadata["normalized_name"] not in MODIFICATION_METADATA
            )
            or metadata["macro_category"] in requested
        ):
            allowed.add(modification_type)
    return tuple(item for item in operation_types() if item in allowed)


def is_screening_type_allowed(
    modification_name: str,
    macro_category: str,
    allowed_terms: Sequence[str],
    *,
    composite: bool = False,
) -> bool:
    """Check a normalized event against task constraints, including event-only types."""

    requested = _requested_terms(allowed_terms)
    name = canonical_term(modification_name)
    macro = canonical_term(macro_category)
    if ALL_SCREENING_MODIFICATIONS in requested:
        return True
    if name in _NORMALIZED_TO_OPERATION and ALL_EXECUTABLE_MODIFICATIONS in requested:
        return True
    if name in requested or _NORMALIZED_TO_OPERATION.get(name) in requested or macro in requested:
        return True
    return composite and COMBINED_MODIFICATION in requested


def validate_regions(values: Sequence[Any], *, field: str) -> tuple[str, ...]:
    normalized: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ModificationSpaceError(f"{field} entries must be canonical region strings")
        region = canonical_term(value)
        if region not in REGION_NAMES:
            raise ModificationSpaceError(
                f"{field} contains {value!r}; allowed regions are {sorted(REGION_NAMES)}"
            )
        normalized.append(region)
    if len(normalized) != len(set(normalized)):
        raise ModificationSpaceError(f"{field} must not contain duplicate regions")
    return tuple(normalized)


def operation_positions(operation: Mapping[str, Any], sequence_length: int) -> tuple[int, ...]:
    """Return all sequence positions chemically claimed by a normalized operation."""

    modification_type = str(operation["type"])
    if modification_type == "C_TERMINAL_AMIDATION":
        return (sequence_length,)
    if modification_type == "N_TERMINAL_ACETYLATION":
        return (1,)
    if modification_type == "D_AMINO_ACID_SUBSTITUTION":
        return tuple(int(item) for item in operation["positions"])
    if modification_type == "LIPIDATION":
        site = operation["attachment_site"]
        return (1,) if site["kind"] == "N_TERMINUS" else (int(site["position"]),)
    if modification_type == "DISULFIDE_BOND":
        return tuple(int(item) for item in operation["cysteine_positions"])
    if modification_type == "HEAD_TO_TAIL_CYCLIZATION":
        return (1, sequence_length)
    if modification_type == "LACTAM_BRIDGE":
        return (int(operation["amine_position"]), int(operation["carboxyl_position"]))
    if modification_type in {
        "N_METHYLATION",
        "ORNITHINE",
        "D_ORNITHINE",
        "DIAMINOBUTYRIC_ACID",
        "D_DIAMINOBUTYRIC_ACID",
        "DIAMINOPROPIONIC_ACID",
        "NORLEUCINE",
        "NONCANONICAL_RESIDUE_SUBSTITUTION",
        "CANONICAL_RESIDUE_SUBSTITUTION",
    }:
        return (int(operation["position"]),)
    if modification_type == "HYDROCARBON_STAPLE":
        return tuple(int(item) for item in operation["positions"])
    if modification_type in {"PEGYLATION", "GLYCOSYLATION", "BRANCHED_LIPIDATION"}:
        return (1,)
    if modification_type == "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION":
        return (1, sequence_length)
    raise ModificationSpaceError(f"unsupported operation type: {modification_type}")


def _position_in_region(position: int, sequence_length: int, region: str) -> bool:
    if region == "ALL":
        return True
    if region == "N_TERMINUS":
        return position == 1
    if region == "C_TERMINUS":
        return position == sequence_length
    if region == "N_TERMINAL_HALF":
        return position <= (sequence_length + 1) // 2
    if region == "C_TERMINAL_HALF":
        return position > sequence_length // 2
    if region == "MIDDLE":
        return 1 < position < sequence_length
    if region == "INTERNAL":
        return 1 < position < sequence_length
    raise ModificationSpaceError(f"unsupported region: {region}")


def operation_matches_regions(
    operation: Mapping[str, Any],
    sequence_length: int,
    *,
    include_regions: Sequence[str],
    exclude_regions: Sequence[str],
) -> bool:
    positions = operation_positions(operation, sequence_length)
    if include_regions and not all(
        any(_position_in_region(position, sequence_length, region) for region in include_regions)
        for position in positions
    ):
        return False
    if any(
        _position_in_region(position, sequence_length, region)
        for position in positions
        for region in exclude_regions
    ):
        return False
    return True


def operation_to_edit(operation: Mapping[str, Any], sequence_length: int) -> dict[str, Any]:
    positions = operation_positions(operation, sequence_length)
    return {
        "edit_type": str(operation["type"]),
        "position": positions[0] if len(positions) == 1 else None,
        "from": None,
        "to": None,
        "parameters": dict(operation),
    }


def _objective_name(value: str) -> str:
    try:
        return PROPERTY_NAMES[value.strip().casefold()]
    except (AttributeError, KeyError) as exc:
        raise ModificationSpaceError(
            f"unsupported generation objective {value!r}; add an explicit mapping before use"
        ) from exc


def generation_request(
    *,
    sequence: str,
    target_family: str,
    objective: Any,
    secondary_objectives: Iterable[Any],
    modification_types: Sequence[str],
    protected_positions: Sequence[int],
) -> dict[str, Any]:
    """Convert State task data to the generation module's validated request contract."""

    direction = getattr(getattr(objective, "direction", None), "value", None)
    if direction not in {"improve", "neutral", "worsen"}:
        raise ModificationSpaceError(f"unsupported generation objective direction: {direction!r}")
    objectives = [
        {
            "property": _objective_name(objective.property),
            "desired_trend": (
                "PRESERVE_OR_IMPROVE" if direction == "neutral" else direction.upper()
            ),
            "priority": 1,
        }
    ]
    seen = {objectives[0]["property"]}
    for item in secondary_objectives:
        name = _objective_name(item.property)
        if name in seen:
            continue
        seen.add(name)
        objectives.append(
            {
                "property": name,
                "desired_trend": "PRESERVE_OR_IMPROVE",
                "priority": len(objectives) + 1,
            }
        )
    return {
        "parent_sequence": sequence,
        "allowed_modifications": list(modification_types),
        "protected_positions": sorted(set(int(item) for item in protected_positions)),
        "candidate_budget": (50 if ASSETS_ROOT == ROOT else GenerationRuleValidator().registry["generation"]["max_candidate_budget"]),
        "design_objective": {
            "target_family": target_family,
            "relative_to": "PARENT",
            "objectives": objectives,
        },
    }


@dataclass(frozen=True, slots=True)
class ExecutableGenerationConstraints:
    modification_types: tuple[str, ...]
    include_regions: tuple[str, ...]
    exclude_regions: tuple[str, ...]
    protected_positions: tuple[int, ...]
    request: Mapping[str, Any]
    context: Mapping[str, Any]


def compile_generation_constraints(state: Any, strategy: Any) -> ExecutableGenerationConstraints:
    """Compile validated Planner strategy into the exact legal generation space."""

    hard_types = set(expand_modification_terms(state.task.hard_constraints.allowed_edit_types))
    strategy_terms = tuple(strategy.edit_types)
    selected_types = set(expand_modification_terms(strategy_terms)) if strategy_terms else hard_types
    disallowed = sorted(selected_types - hard_types)
    if disallowed:
        raise ModificationSpaceError(
            f"Planner strategy requests types outside task hard constraints: {disallowed}"
        )
    if not selected_types:
        raise ModificationSpaceError(
            "the selected strategy contains only event-backed modification types; "
            "provide a complete external structure through a screening candidate instead of GENERATE"
        )
    include_regions = validate_regions(strategy.regions, field="edit_strategy.regions")
    exclude_regions = validate_regions(
        strategy.exclude_regions, field="edit_strategy.exclude_regions"
    )
    overlap = sorted(set(include_regions) & set(exclude_regions))
    if overlap:
        raise ModificationSpaceError(f"generation regions cannot both include and exclude {overlap}")
    protected = tuple(sorted(set(int(item) for item in strategy.protected_positions)))
    length = len(state.task.source_sequence)
    invalid = [item for item in protected if not 1 <= item <= length]
    if invalid:
        raise ModificationSpaceError(f"protected positions exceed source sequence length: {invalid}")
    request = generation_request(
        sequence=state.task.source_sequence,
        target_family=state.task.target_family,
        objective=state.task.objective,
        secondary_objectives=state.task.secondary_objectives,
        modification_types=tuple(item for item in operation_types() if item in selected_types),
        protected_positions=protected,
    )
    try:
        context = GenerationRuleValidator().analyze_request(request)
    except ContractError as exc:
        raise ModificationSpaceError(str(exc)) from exc
    return ExecutableGenerationConstraints(
        modification_types=tuple(context["applicable_modifications"]),
        include_regions=include_regions,
        exclude_regions=exclude_regions,
        protected_positions=protected,
        request=request,
        context=context,
    )


def enumerate_operations(constraints: ExecutableGenerationConstraints) -> list[dict[str, Any]]:
    """Enumerate each schema-valid atomic operation in stable registry order."""

    operations: list[dict[str, Any]] = []
    for modification_type in constraints.modification_types:
        space = constraints.context["applicable_modifications"][modification_type]
        if modification_type in {"C_TERMINAL_AMIDATION", "N_TERMINAL_ACETYLATION", "HEAD_TO_TAIL_CYCLIZATION"}:
            operations.append({"type": modification_type})
        elif modification_type == "D_AMINO_ACID_SUBSTITUTION":
            operations.extend(
                {"type": modification_type, "positions": list(positions)}
                for positions in [
                    *([item] for item in space["legal_positions"]),
                    *space["legal_position_pairs"],
                ]
            )
        elif modification_type == "LIPIDATION":
            operations.extend(
                {
                    "type": modification_type,
                    "attachment_site": dict(site),
                    "lipid_id": lipid_id,
                }
                for site in space["legal_attachment_sites"]
                for lipid_id in space["legal_lipid_ids"]
            )
        elif modification_type == "DISULFIDE_BOND":
            operations.extend(
                {"type": modification_type, "cysteine_positions": list(pair)}
                for pair in space["legal_cysteine_pairs"]
            )
        elif modification_type == "LACTAM_BRIDGE":
            operations.extend({"type": modification_type, **dict(pair)} for pair in space["legal_pairs"])
        elif modification_type == "HYDROCARBON_STAPLE":
            operations.extend(
                {
                    "type": modification_type,
                    "positions": list(pair),
                    "staple_id": staple_id,
                }
                for pair in space["legal_position_pairs"]
                for staple_id in space["legal_staple_ids"]
            )
        elif modification_type == "CANONICAL_RESIDUE_SUBSTITUTION":
            operations.extend({"type": modification_type, **item} for item in space["legal_substitutions"])
        elif modification_type == "NONCANONICAL_RESIDUE_SUBSTITUTION":
            operations.extend(
                {
                    "type": modification_type,
                    "position": int(position),
                    "residue_id": residue_id,
                }
                for position in space["legal_positions"]
                for residue_id in space["legal_residue_ids"]
            )
        elif modification_type == "PEGYLATION":
            operations.extend(
                {
                    "type": modification_type,
                    "attachment_site": dict(site),
                    "peg_id": peg_id,
                }
                for site in space["legal_attachment_sites"]
                for peg_id in space["legal_peg_ids"]
            )
        elif modification_type == "GLYCOSYLATION":
            operations.append(
                {"type": modification_type, "glycan_id": space["legal_glycan_ids"][0]}
            )
        elif modification_type == "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION":
            if space["unique_space_size"]:
                operations.append(
                    {
                        "type": modification_type,
                        "template_id": space["legal_template_ids"][0],
                    }
                )
        elif modification_type == "BRANCHED_LIPIDATION":
            operations.append(
                {
                    "type": modification_type,
                    "attachment_site": dict(space["legal_attachment_sites"][0]),
                    "scaffold_id": space["legal_scaffold_ids"][0],
                    "lipid_id": space["legal_lipid_ids"][0],
                }
            )
        else:
            operations.extend(
                {"type": modification_type, "position": int(position)}
                for position in space["legal_positions"]
            )

    sequence_length = len(constraints.request["parent_sequence"])
    validator = GenerationRuleValidator()
    return [
        validator.normalize_operation(
            constraints.request["parent_sequence"],
            operation,
            protected_positions=list(constraints.protected_positions),
        )
        for operation in operations
        if operation_matches_regions(
            operation,
            sequence_length,
            include_regions=constraints.include_regions,
            exclude_regions=constraints.exclude_regions,
        )
    ]
