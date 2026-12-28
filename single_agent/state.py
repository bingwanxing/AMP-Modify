"""Typed, serializable design state for the single-agent implementation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence, TypeVar


# 1.3 adds an explicit chemical baseline for already-modified parents.
SCHEMA_VERSION = "1.3"
_SEQUENCE_PATTERN = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{5,100}$")
_TARGET_FAMILIES = frozenset(
    {
        "Enterobacteriaceae",
        "Pseudomonadaceae",
        "Staphylococcaceae",
        "Enterococcaceae",
        "other Gram-negative",
        "other Gram-positive",
        "fungi",
    }
)
_EnumT = TypeVar("_EnumT", bound=Enum)


class StateValidationError(ValueError):
    """Raised when a state object violates its local or cross-object contract."""


class ObjectiveDirection(str, Enum):
    IMPROVE = "improve"
    NEUTRAL = "neutral"
    WORSEN = "worsen"


class SecondaryDirection(str, Enum):
    MAINTAIN = "maintain"
    IMPROVE = "improve"
    WORSEN = "worsen"


class EvidenceRelation(str, Enum):
    SUPPORT = "support"
    CONFLICT = "conflict"


class HypothesisStatus(str, Enum):
    ACTIVE = "active"
    SUPPORTED = "supported"
    PARTIALLY_REJECTED = "partially_rejected"
    REJECTED = "rejected"
    UNCERTAIN = "uncertain"


class CandidateStatus(str, Enum):
    GENERATED = "generated"
    INVALID = "invalid"
    EVALUATED = "evaluated"
    SELECTED = "selected"
    REJECTED = "rejected"


class Serializable:
    def to_dict(self) -> dict[str, Any]:
        value = _to_jsonable(self)
        if not isinstance(value, dict):
            raise TypeError("serializable state component must encode as an object")
        return value


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        output: dict[str, Any] = {}
        for item in fields(value):
            key = item.metadata.get("json_name", item.name)
            output[key] = _to_jsonable(getattr(value, item.name))
        return output
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def _as_mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise StateValidationError(f"{path} must be an object")
    try:
        encoded = json.dumps(value, ensure_ascii=True, allow_nan=False)
        copied = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise StateValidationError(f"{path} must contain JSON-compatible values: {exc}") from exc
    if not isinstance(copied, dict) or not all(isinstance(key, str) for key in copied):
        raise StateValidationError(f"{path} must use string keys")
    return copied


def _check_keys(
    value: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str] = frozenset(),
    path: str,
) -> None:
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required - optional)
    if missing:
        raise StateValidationError(f"{path} is missing required fields: {missing}")
    if unknown:
        raise StateValidationError(f"{path} contains unknown fields: {unknown}")


def _enum(enum_type: type[_EnumT], value: Any, path: str) -> _EnumT:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        allowed = [item.value for item in enum_type]
        raise StateValidationError(f"{path} must be one of {allowed}") from exc


def _nonempty(value: str, path: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise StateValidationError(f"{path} must be a non-empty string")


def _nonnegative(value: int | float, path: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise StateValidationError(f"{path} must be a finite number")
    if value < 0:
        raise StateValidationError(f"{path} must be >= 0")


def _probability(value: float, path: str) -> None:
    _nonnegative(value, path)
    if value > 1:
        raise StateValidationError(f"{path} must be <= 1")


def _unique_nonempty(values: Sequence[str], path: str) -> None:
    for index, value in enumerate(values):
        _nonempty(value, f"{path}[{index}]")
    if len(values) != len(set(values)):
        raise StateValidationError(f"{path} must not contain duplicates")


@dataclass(frozen=True, slots=True)
class ObjectiveSpec(Serializable):
    property: str
    direction: ObjectiveDirection
    target_delta: float | None = None

    def __post_init__(self) -> None:
        _nonempty(self.property, "objective.property")
        if self.target_delta is not None:
            _nonnegative(self.target_delta, "objective.target_delta")

    def directional_delta(self, baseline: float, candidate: float) -> float:
        """Return a delta for which positive always means movement toward the objective."""
        raw_delta = candidate - baseline
        if self.direction is ObjectiveDirection.NEUTRAL:
            raise ValueError("neutral objectives must be ranked by frozen pair-neutral probability")
        return raw_delta if self.direction is ObjectiveDirection.IMPROVE else -raw_delta

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ObjectiveSpec":
        raw = _as_mapping(value, "objective")
        _check_keys(raw, required={"property", "direction", "target_delta"}, path="objective")
        return cls(
            property=raw["property"],
            direction=_enum(ObjectiveDirection, raw["direction"], "objective.direction"),
            target_delta=raw["target_delta"],
        )


@dataclass(frozen=True, slots=True)
class SecondaryObjective(Serializable):
    property: str
    direction: SecondaryDirection
    weight: float

    def __post_init__(self) -> None:
        _nonempty(self.property, "secondary_objective.property")
        _nonnegative(self.weight, "secondary_objective.weight")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SecondaryObjective":
        raw = _as_mapping(value, "secondary_objective")
        _check_keys(raw, required={"property", "direction", "weight"}, path="secondary_objective")
        return cls(
            property=raw["property"],
            direction=_enum(
                SecondaryDirection, raw["direction"], "secondary_objective.direction"
            ),
            weight=raw["weight"],
        )


@dataclass(frozen=True, slots=True)
class HardConstraints(Serializable):
    max_edits: int
    allowed_edit_types: tuple[str, ...]
    forbidden_residues: tuple[str, ...] = ()
    length_range: tuple[int, int] = (5, 100)

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_edits, bool)
            or not isinstance(self.max_edits, int)
            or not 1 <= self.max_edits <= 8
        ):
            raise StateValidationError("hard_constraints.max_edits must be an integer from 1 to 8")
        _unique_nonempty(self.allowed_edit_types, "hard_constraints.allowed_edit_types")
        if not self.allowed_edit_types:
            raise StateValidationError("hard_constraints.allowed_edit_types must not be empty")
        try:
            from single_agent.modification_space import expand_modification_terms

            expand_modification_terms(self.allowed_edit_types)
        except ValueError as exc:
            raise StateValidationError(str(exc)) from exc
        _unique_nonempty(self.forbidden_residues, "hard_constraints.forbidden_residues")
        if len(self.length_range) != 2:
            raise StateValidationError("hard_constraints.length_range must contain [min, max]")
        minimum, maximum = self.length_range
        if (
            isinstance(minimum, bool)
            or isinstance(maximum, bool)
            or not isinstance(minimum, int)
            or not isinstance(maximum, int)
            or minimum < 1
            or maximum < minimum
        ):
            raise StateValidationError("hard_constraints.length_range must be increasing positive integers")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "HardConstraints":
        raw = _as_mapping(value, "hard_constraints")
        _check_keys(
            raw,
            required={"max_edits", "allowed_edit_types", "forbidden_residues", "length_range"},
            path="hard_constraints",
        )
        return cls(
            max_edits=raw["max_edits"],
            allowed_edit_types=tuple(raw["allowed_edit_types"]),
            forbidden_residues=tuple(raw["forbidden_residues"]),
            length_range=tuple(raw["length_range"]),
        )


@dataclass(frozen=True, slots=True)
class GenerationRequirement(Serializable):
    min_candidates: int
    desired_candidates: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_candidates, bool)
            or isinstance(self.desired_candidates, bool)
            or not isinstance(self.min_candidates, int)
            or not isinstance(self.desired_candidates, int)
            or self.min_candidates < 1
            or self.desired_candidates < self.min_candidates
        ):
            raise StateValidationError(
                "generation_requirement must satisfy desired_candidates >= min_candidates >= 1"
            )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GenerationRequirement":
        raw = _as_mapping(value, "generation_requirement")
        _check_keys(
            raw,
            required={"min_candidates", "desired_candidates"},
            path="generation_requirement",
        )
        return cls(raw["min_candidates"], raw["desired_candidates"])


@dataclass(frozen=True, slots=True)
class ParentChemicalContext(Serializable):
    """Exact structure and inherited chemistry of the task's parent entity.

    ``reconstruction_operations`` is ``None`` when the parent graph cannot be
    rebuilt from the standard sequence. Such a parent remains screenable, but
    it cannot be extended automatically without a caller-supplied product
    structure.
    """

    isomeric_smiles: str
    modification_events: tuple[Mapping[str, Any], ...]
    reconstruction_operations: tuple[Mapping[str, Any], ...] | None = None

    def __post_init__(self) -> None:
        _nonempty(self.isomeric_smiles, "parent_chemical_context.isomeric_smiles")
        if not self.modification_events:
            raise StateValidationError(
                "parent_chemical_context.modification_events must not be empty"
            )
        object.__setattr__(
            self,
            "modification_events",
            tuple(
                _as_mapping(item, "parent_chemical_context.modification_events[]")
                for item in self.modification_events
            ),
        )
        if self.reconstruction_operations is not None:
            object.__setattr__(
                self,
                "reconstruction_operations",
                tuple(
                    _as_mapping(item, "parent_chemical_context.reconstruction_operations[]")
                    for item in self.reconstruction_operations
                ),
            )

    @property
    def automatically_extendable(self) -> bool:
        return self.reconstruction_operations is not None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ParentChemicalContext":
        raw = _as_mapping(value, "parent_chemical_context")
        _check_keys(
            raw,
            required={
                "isomeric_smiles",
                "modification_events",
                "reconstruction_operations",
            },
            path="parent_chemical_context",
        )
        reconstruction = raw["reconstruction_operations"]
        if reconstruction is not None and not isinstance(reconstruction, list):
            raise StateValidationError(
                "parent_chemical_context.reconstruction_operations must be an array or null"
            )
        return cls(
            isomeric_smiles=raw["isomeric_smiles"],
            modification_events=tuple(raw["modification_events"]),
            reconstruction_operations=(
                None if reconstruction is None else tuple(reconstruction)
            ),
        )


@dataclass(frozen=True, slots=True)
class TaskSpec(Serializable):
    source_sequence: str
    target_family: str
    objective: ObjectiveSpec
    secondary_objectives: tuple[SecondaryObjective, ...]
    hard_constraints: HardConstraints
    generation_requirement: GenerationRequirement
    parent_chemical_context: ParentChemicalContext | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source_sequence, str) or not _SEQUENCE_PATTERN.fullmatch(
            self.source_sequence
        ):
            raise StateValidationError(
                "task.source_sequence must contain 5-100 standard uppercase amino-acid letters"
            )
        if self.target_family not in _TARGET_FAMILIES:
            raise StateValidationError(
                "task.target_family must be one of "
                f"{sorted(_TARGET_FAMILIES)} for Jiayifilter screening"
            )
        minimum, maximum = self.hard_constraints.length_range
        if not minimum <= len(self.source_sequence) <= maximum:
            raise StateValidationError(
                "task.source_sequence length must satisfy hard_constraints.length_range"
            )
        properties = [item.property for item in self.secondary_objectives]
        if len(properties) != len(set(properties)):
            raise StateValidationError("task.secondary_objectives properties must be unique")
        if self.objective.property in properties:
            raise StateValidationError(
                "task primary property must not be repeated in secondary_objectives"
            )
        if self.parent_chemical_context is not None:
            try:
                from filtering.jiayifilter_adapter import adapt_chemical_entity
                from smiles.compiler import CandidateStructureCompiler

                adapt_chemical_entity(
                    parent_sequence=self.source_sequence,
                    isomeric_smiles=self.parent_chemical_context.isomeric_smiles,
                    modification_events=self.parent_chemical_context.modification_events,
                )
                CandidateStructureCompiler().validate_parent_chemical_context(
                    self.source_sequence,
                    self.parent_chemical_context.to_dict(),
                )
            except (RuntimeError, ValueError) as exc:
                raise StateValidationError(
                    f"task.parent_chemical_context is invalid: {exc}"
                ) from exc

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TaskSpec":
        raw = _as_mapping(value, "task")
        _check_keys(
            raw,
            required={
                "source_sequence",
                "target_family",
                "objective",
                "secondary_objectives",
                "hard_constraints",
                "generation_requirement",
            },
            optional={"parent_chemical_context"},
            path="task",
        )
        return cls(
            source_sequence=raw["source_sequence"],
            target_family=raw["target_family"],
            objective=ObjectiveSpec.from_dict(raw["objective"]),
            secondary_objectives=tuple(
                SecondaryObjective.from_dict(item) for item in raw["secondary_objectives"]
            ),
            hard_constraints=HardConstraints.from_dict(raw["hard_constraints"]),
            generation_requirement=GenerationRequirement.from_dict(
                raw["generation_requirement"]
            ),
            parent_chemical_context=(
                ParentChemicalContext.from_dict(raw["parent_chemical_context"])
                if raw.get("parent_chemical_context") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class SequenceAnnotation(Serializable):
    id: str
    region: Any
    feature: str
    confidence: float

    def __post_init__(self) -> None:
        _nonempty(self.id, "sequence_annotation.id")
        _nonempty(self.feature, "sequence_annotation.feature")
        _probability(self.confidence, "sequence_annotation.confidence")
        _to_jsonable(self.region)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SequenceAnnotation":
        raw = _as_mapping(value, "sequence_annotation")
        _check_keys(raw, required={"id", "region", "feature", "confidence"}, path="sequence_annotation")
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class KnowledgeEvidence(Serializable):
    id: str
    claim: str
    source: str
    support: EvidenceRelation
    confidence: float

    def __post_init__(self) -> None:
        _nonempty(self.id, "knowledge_evidence.id")
        _nonempty(self.claim, "knowledge_evidence.claim")
        _nonempty(self.source, "knowledge_evidence.source")
        _probability(self.confidence, "knowledge_evidence.confidence")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "KnowledgeEvidence":
        raw = _as_mapping(value, "knowledge_evidence")
        _check_keys(
            raw,
            required={"id", "claim", "source", "support", "confidence"},
            path="knowledge_evidence",
        )
        raw["support"] = _enum(EvidenceRelation, raw["support"], "knowledge_evidence.support")
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class ToolObservation(Serializable):
    id: str
    tool: str
    query: Any
    result: Any
    round: int

    def __post_init__(self) -> None:
        _nonempty(self.id, "tool_observation.id")
        _nonempty(self.tool, "tool_observation.tool")
        if isinstance(self.round, bool) or not isinstance(self.round, int) or self.round < 0:
            raise StateValidationError("tool_observation.round must be a non-negative integer")
        _to_jsonable(self.query)
        _to_jsonable(self.result)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ToolObservation":
        raw = _as_mapping(value, "tool_observation")
        _check_keys(raw, required={"id", "tool", "query", "result", "round"}, path="tool_observation")
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class UncertaintyState(Serializable):
    overall: float = 1.0
    sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _probability(self.overall, "uncertainty.overall")
        _unique_nonempty(self.sources, "uncertainty.sources")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "UncertaintyState":
        raw = _as_mapping(value, "uncertainty")
        _check_keys(raw, required={"overall", "sources"}, path="uncertainty")
        return cls(overall=raw["overall"], sources=tuple(raw["sources"]))


@dataclass(frozen=True, slots=True)
class EvidenceState(Serializable):
    baseline_features: Mapping[str, Any] = field(default_factory=dict)
    sequence_annotations: tuple[SequenceAnnotation, ...] = ()
    knowledge_evidence: tuple[KnowledgeEvidence, ...] = ()
    tool_observations: tuple[ToolObservation, ...] = ()
    uncertainty: UncertaintyState = field(default_factory=UncertaintyState)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "baseline_features", _as_mapping(self.baseline_features, "evidence.baseline_features")
        )
        identifiers = [
            *(item.id for item in self.sequence_annotations),
            *(item.id for item in self.knowledge_evidence),
            *(item.id for item in self.tool_observations),
        ]
        if len(identifiers) != len(set(identifiers)):
            raise StateValidationError("evidence identifiers must be unique across evidence types")

    @property
    def evidence_ids(self) -> set[str]:
        return {
            *(item.id for item in self.sequence_annotations),
            *(item.id for item in self.knowledge_evidence),
            *(item.id for item in self.tool_observations),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "EvidenceState":
        raw = _as_mapping(value, "evidence")
        _check_keys(
            raw,
            required={
                "baseline_features",
                "sequence_annotations",
                "knowledge_evidence",
                "tool_observations",
                "uncertainty",
            },
            path="evidence",
        )
        return cls(
            baseline_features=raw["baseline_features"],
            sequence_annotations=tuple(
                SequenceAnnotation.from_dict(item) for item in raw["sequence_annotations"]
            ),
            knowledge_evidence=tuple(
                KnowledgeEvidence.from_dict(item) for item in raw["knowledge_evidence"]
            ),
            tool_observations=tuple(
                ToolObservation.from_dict(item) for item in raw["tool_observations"]
            ),
            uncertainty=UncertaintyState.from_dict(raw["uncertainty"]),
        )


@dataclass(frozen=True, slots=True)
class ExpectedEffect(Serializable):
    target_property: float
    secondary_properties: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonnegative(abs(self.target_property), "expected_effect.target_property")
        copied = _as_mapping(self.secondary_properties, "expected_effect.secondary_properties")
        for key, value in copied.items():
            _nonempty(key, "expected_effect.secondary_properties key")
            _nonnegative(abs(value), f"expected_effect.secondary_properties.{key}")
        object.__setattr__(self, "secondary_properties", copied)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExpectedEffect":
        raw = _as_mapping(value, "expected_effect")
        _check_keys(
            raw,
            required={"target_property", "secondary_properties"},
            path="expected_effect",
        )
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class SuggestedEditStrategy(Serializable):
    regions: tuple[Any, ...] = ()
    edit_types: tuple[str, ...] = ()
    property_direction: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _unique_nonempty(self.edit_types, "suggested_edit_strategy.edit_types")
        object.__setattr__(
            self,
            "property_direction",
            _as_mapping(self.property_direction, "suggested_edit_strategy.property_direction"),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SuggestedEditStrategy":
        raw = _as_mapping(value, "suggested_edit_strategy")
        _check_keys(
            raw,
            required={"regions", "edit_types", "property_direction"},
            path="suggested_edit_strategy",
        )
        return cls(
            regions=tuple(raw["regions"]),
            edit_types=tuple(raw["edit_types"]),
            property_direction=raw["property_direction"],
        )


@dataclass(frozen=True, slots=True)
class Hypothesis(Serializable):
    id: str
    statement: str
    expected_effect: ExpectedEffect
    confidence: float
    supporting_evidence: tuple[str, ...]
    conflicting_evidence: tuple[str, ...]
    suggested_edit_strategy: SuggestedEditStrategy
    status: HypothesisStatus

    def __post_init__(self) -> None:
        _nonempty(self.id, "hypothesis.id")
        _nonempty(self.statement, "hypothesis.statement")
        _probability(self.confidence, "hypothesis.confidence")
        _unique_nonempty(self.supporting_evidence, "hypothesis.supporting_evidence")
        _unique_nonempty(self.conflicting_evidence, "hypothesis.conflicting_evidence")
        overlap = set(self.supporting_evidence) & set(self.conflicting_evidence)
        if overlap:
            raise StateValidationError(
                f"hypothesis evidence cannot both support and conflict: {sorted(overlap)}"
            )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Hypothesis":
        raw = _as_mapping(value, "hypothesis")
        _check_keys(
            raw,
            required={
                "id",
                "statement",
                "expected_effect",
                "confidence",
                "supporting_evidence",
                "conflicting_evidence",
                "suggested_edit_strategy",
                "status",
            },
            path="hypothesis",
        )
        return cls(
            id=raw["id"],
            statement=raw["statement"],
            expected_effect=ExpectedEffect.from_dict(raw["expected_effect"]),
            confidence=raw["confidence"],
            supporting_evidence=tuple(raw["supporting_evidence"]),
            conflicting_evidence=tuple(raw["conflicting_evidence"]),
            suggested_edit_strategy=SuggestedEditStrategy.from_dict(
                raw["suggested_edit_strategy"]
            ),
            status=_enum(HypothesisStatus, raw["status"], "hypothesis.status"),
        )


@dataclass(frozen=True, slots=True)
class Edit(Serializable):
    edit_type: str
    position: int | None = None
    from_residue: str | None = field(default=None, metadata={"json_name": "from"})
    to_residue: str | None = field(default=None, metadata={"json_name": "to"})
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.edit_type, "edit.edit_type")
        if self.position is not None and (
            isinstance(self.position, bool) or not isinstance(self.position, int) or self.position < 1
        ):
            raise StateValidationError("edit.position must be a positive integer or null")
        if (self.from_residue is None) != (self.to_residue is None):
            raise StateValidationError("edit.from and edit.to must either both be set or both be null")
        if self.from_residue is not None:
            _nonempty(self.from_residue, "edit.from")
            _nonempty(self.to_residue or "", "edit.to")
        object.__setattr__(self, "parameters", _as_mapping(self.parameters, "edit.parameters"))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Edit":
        raw = _as_mapping(value, "edit")
        _check_keys(
            raw,
            required={"edit_type", "position", "from", "to", "parameters"},
            path="edit",
        )
        return cls(
            edit_type=raw["edit_type"],
            position=raw["position"],
            from_residue=raw["from"],
            to_residue=raw["to"],
            parameters=raw["parameters"],
        )


@dataclass(frozen=True, slots=True)
class ConstraintCheck(Serializable):
    passed: bool
    violations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.passed, bool):
            raise StateValidationError("constraint_check.passed must be boolean")
        _unique_nonempty(self.violations, "constraint_check.violations")
        if self.passed and self.violations:
            raise StateValidationError("a passed constraint check cannot contain violations")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ConstraintCheck":
        raw = _as_mapping(value, "constraint_check")
        _check_keys(raw, required={"passed", "violations"}, path="constraint_check")
        return cls(passed=raw["passed"], violations=tuple(raw["violations"]))


@dataclass(frozen=True, slots=True)
class ExternalEvaluation(Serializable):
    target_score: float
    secondary_scores: Mapping[str, float]
    qualified: bool
    uncertainty: float | None = None

    def __post_init__(self) -> None:
        _nonnegative(abs(self.target_score), "external_evaluation.target_score")
        if not isinstance(self.qualified, bool):
            raise StateValidationError("external_evaluation.qualified must be boolean")
        copied = _as_mapping(self.secondary_scores, "external_evaluation.secondary_scores")
        for key, value in copied.items():
            _nonempty(key, "external_evaluation.secondary_scores key")
            _nonnegative(abs(value), f"external_evaluation.secondary_scores.{key}")
        object.__setattr__(self, "secondary_scores", copied)
        if self.uncertainty is not None:
            _probability(self.uncertainty, "external_evaluation.uncertainty")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExternalEvaluation":
        raw = _as_mapping(value, "external_evaluation")
        _check_keys(
            raw,
            required={"target_score", "secondary_scores", "qualified", "uncertainty"},
            path="external_evaluation",
        )
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class Candidate(Serializable):
    id: str
    sequence: str
    parent: str
    edits: tuple[Edit, ...]
    hypothesis_id: str
    rationale: str
    constraint_check: ConstraintCheck
    tool_predictions: Mapping[str, Any]
    external_evaluation: ExternalEvaluation | None
    objective_delta: float | None
    edit_distance: int
    status: CandidateStatus
    operations: tuple[Mapping[str, Any], ...] = ()
    event_backed_input: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _nonempty(self.id, "candidate.id")
        _nonempty(self.sequence, "candidate.sequence")
        _nonempty(self.parent, "candidate.parent")
        _nonempty(self.hypothesis_id, "candidate.hypothesis_id")
        _nonempty(self.rationale, "candidate.rationale")
        if (
            isinstance(self.edit_distance, bool)
            or not isinstance(self.edit_distance, int)
            or self.edit_distance < 0
        ):
            raise StateValidationError("candidate.edit_distance must be a non-negative integer")
        if self.edit_distance < len(self.edits):
            raise StateValidationError("candidate.edit_distance cannot be smaller than len(edits)")
        object.__setattr__(
            self, "tool_predictions", _as_mapping(self.tool_predictions, "candidate.tool_predictions")
        )
        object.__setattr__(
            self,
            "operations",
            tuple(_as_mapping(item, "candidate.operations[]") for item in self.operations),
        )
        if self.event_backed_input is not None:
            external = _as_mapping(self.event_backed_input, "candidate.event_backed_input")
            if self.operations:
                raise StateValidationError(
                    "event-backed candidate must not also declare generated operations"
                )
            if not isinstance(external.get("isomeric_smiles"), str) or not external[
                "isomeric_smiles"
            ].strip():
                raise StateValidationError(
                    "candidate.event_backed_input requires a non-empty isomeric_smiles"
                )
            events = external.get("modification_events")
            if not isinstance(events, list) or not events or not all(
                isinstance(item, Mapping) for item in events
            ):
                raise StateValidationError(
                    "candidate.event_backed_input requires a non-empty modification_events array"
                )
            object.__setattr__(self, "event_backed_input", external)
        elif not self.operations:
            raise StateValidationError(
                "candidate requires generated operations or an event_backed_input structure"
            )
        if self.objective_delta is not None:
            _nonnegative(abs(self.objective_delta), "candidate.objective_delta")
        evaluated = self.status in {
            CandidateStatus.EVALUATED,
            CandidateStatus.SELECTED,
            CandidateStatus.REJECTED,
        }
        if evaluated and self.external_evaluation is None:
            raise StateValidationError(
                f"candidate with status {self.status.value!r} requires external_evaluation"
            )
        if self.external_evaluation is not None and self.objective_delta is None:
            raise StateValidationError("evaluated candidate requires objective_delta")
        if self.status is CandidateStatus.INVALID and self.constraint_check.passed:
            raise StateValidationError("invalid candidate must fail constraint_check")
        if self.external_evaluation is not None and self.external_evaluation.qualified:
            if not self.constraint_check.passed:
                raise StateValidationError("qualified candidate must pass constraint_check")
            if self.status is CandidateStatus.INVALID:
                raise StateValidationError("invalid candidate cannot be qualified")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Candidate":
        raw = _as_mapping(value, "candidate")
        _check_keys(
            raw,
            required={
                "id",
                "sequence",
                "parent",
                "edits",
                "hypothesis_id",
                "rationale",
                "constraint_check",
                "tool_predictions",
                "external_evaluation",
                "objective_delta",
                "edit_distance",
                "status",
                "operations",
            },
            optional={"event_backed_input"},
            path="candidate",
        )
        return cls(
            id=raw["id"],
            sequence=raw["sequence"],
            parent=raw["parent"],
            edits=tuple(Edit.from_dict(item) for item in raw["edits"]),
            hypothesis_id=raw["hypothesis_id"],
            rationale=raw["rationale"],
            constraint_check=ConstraintCheck.from_dict(raw["constraint_check"]),
            tool_predictions=raw["tool_predictions"],
            external_evaluation=(
                ExternalEvaluation.from_dict(raw["external_evaluation"])
                if raw["external_evaluation"] is not None
                else None
            ),
            objective_delta=raw["objective_delta"],
            edit_distance=raw["edit_distance"],
            status=_enum(CandidateStatus, raw["status"], "candidate.status"),
            operations=tuple(raw["operations"]),
            event_backed_input=raw.get("event_backed_input"),
        )


@dataclass(frozen=True, slots=True)
class CandidateState(Serializable):
    candidates: tuple[Candidate, ...] = ()

    def __post_init__(self) -> None:
        identifiers = [candidate.id for candidate in self.candidates]
        if len(identifiers) != len(set(identifiers)):
            raise StateValidationError("candidate identifiers must be unique")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CandidateState":
        raw = _as_mapping(value, "candidates")
        _check_keys(raw, required={"candidates"}, path="candidates")
        return cls(tuple(Candidate.from_dict(item) for item in raw["candidates"]))


@dataclass(frozen=True, slots=True)
class SearchBudget(Serializable):
    max_iterations: int
    remaining_iterations: int
    tool_calls_remaining: int

    def __post_init__(self) -> None:
        for name, value in (
            ("max_iterations", self.max_iterations),
            ("remaining_iterations", self.remaining_iterations),
            ("tool_calls_remaining", self.tool_calls_remaining),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise StateValidationError(f"search.budget.{name} must be a non-negative integer")
        if self.max_iterations < 1:
            raise StateValidationError("search.budget.max_iterations must be >= 1")
        if self.remaining_iterations > self.max_iterations:
            raise StateValidationError(
                "search.budget.remaining_iterations cannot exceed max_iterations"
            )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SearchBudget":
        raw = _as_mapping(value, "search.budget")
        _check_keys(
            raw,
            required={"max_iterations", "remaining_iterations", "tool_calls_remaining"},
            path="search.budget",
        )
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class CandidateStatistics(Serializable):
    num_generated: int = 0
    num_valid: int = 0
    num_qualified: int = 0
    best_objective_delta: float = 0.0
    mean_top_k_score: float = 0.0
    diversity: float = 0.0
    uncertainty: float = 1.0

    def __post_init__(self) -> None:
        if not (
            isinstance(self.num_generated, int)
            and not isinstance(self.num_generated, bool)
            and isinstance(self.num_valid, int)
            and not isinstance(self.num_valid, bool)
            and isinstance(self.num_qualified, int)
            and not isinstance(self.num_qualified, bool)
            and self.num_generated >= self.num_valid >= self.num_qualified >= 0
        ):
            raise StateValidationError(
                "candidate statistics must satisfy generated >= valid >= qualified >= 0"
            )
        _nonnegative(abs(self.best_objective_delta), "candidate_statistics.best_objective_delta")
        _nonnegative(abs(self.mean_top_k_score), "candidate_statistics.mean_top_k_score")
        _probability(self.diversity, "candidate_statistics.diversity")
        _probability(self.uncertainty, "candidate_statistics.uncertainty")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CandidateStatistics":
        raw = _as_mapping(value, "search.candidate_statistics")
        _check_keys(
            raw,
            required={
                "num_generated",
                "num_valid",
                "num_qualified",
                "best_objective_delta",
                "mean_top_k_score",
                "diversity",
                "uncertainty",
            },
            path="search.candidate_statistics",
        )
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class ProgressState(Serializable):
    improvement_from_last_round: float = 0.0
    stagnation_rounds: int = 0

    def __post_init__(self) -> None:
        _nonnegative(abs(self.improvement_from_last_round), "search.progress.improvement_from_last_round")
        if (
            isinstance(self.stagnation_rounds, bool)
            or not isinstance(self.stagnation_rounds, int)
            or self.stagnation_rounds < 0
        ):
            raise StateValidationError("search.progress.stagnation_rounds must be >= 0")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ProgressState":
        raw = _as_mapping(value, "search.progress")
        _check_keys(
            raw,
            required={"improvement_from_last_round", "stagnation_rounds"},
            path="search.progress",
        )
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class SearchState(Serializable):
    iteration: int
    budget: SearchBudget
    candidate_statistics: CandidateStatistics = field(default_factory=CandidateStatistics)
    progress: ProgressState = field(default_factory=ProgressState)

    def __post_init__(self) -> None:
        if isinstance(self.iteration, bool) or not isinstance(self.iteration, int) or self.iteration < 0:
            raise StateValidationError("search.iteration must be a non-negative integer")
        if self.iteration > self.budget.max_iterations:
            raise StateValidationError("search.iteration cannot exceed budget.max_iterations")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SearchState":
        raw = _as_mapping(value, "search")
        _check_keys(
            raw,
            required={"iteration", "budget", "candidate_statistics", "progress"},
            path="search",
        )
        return cls(
            iteration=raw["iteration"],
            budget=SearchBudget.from_dict(raw["budget"]),
            candidate_statistics=CandidateStatistics.from_dict(raw["candidate_statistics"]),
            progress=ProgressState.from_dict(raw["progress"]),
        )


@dataclass(frozen=True, slots=True)
class PatternRecord(Serializable):
    pattern: str
    observation: str
    planner_implication: str
    hypothesis_ids: tuple[str, ...] = ()
    candidate_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _nonempty(self.pattern, "pattern_record.pattern")
        _nonempty(self.observation, "pattern_record.observation")
        _nonempty(self.planner_implication, "pattern_record.planner_implication")
        _unique_nonempty(self.hypothesis_ids, "pattern_record.hypothesis_ids")
        _unique_nonempty(self.candidate_ids, "pattern_record.candidate_ids")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PatternRecord":
        raw = _as_mapping(value, "pattern_record")
        _check_keys(
            raw,
            required={
                "pattern",
                "observation",
                "planner_implication",
                "hypothesis_ids",
                "candidate_ids",
            },
            path="pattern_record",
        )
        return cls(
            pattern=raw["pattern"],
            observation=raw["observation"],
            planner_implication=raw["planner_implication"],
            hypothesis_ids=tuple(raw["hypothesis_ids"]),
            candidate_ids=tuple(raw["candidate_ids"]),
        )


@dataclass(frozen=True, slots=True)
class MemoryState(Serializable):
    decision_history: tuple[Mapping[str, Any], ...] = ()
    successful_patterns: tuple[PatternRecord, ...] = ()
    failed_patterns: tuple[PatternRecord, ...] = ()
    rejected_hypotheses: tuple[str, ...] = ()
    tool_history: tuple[ToolObservation, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "decision_history",
            tuple(_as_mapping(item, "memory.decision_history[]") for item in self.decision_history),
        )
        _unique_nonempty(self.rejected_hypotheses, "memory.rejected_hypotheses")
        identifiers = [item.id for item in self.tool_history]
        if len(identifiers) != len(set(identifiers)):
            raise StateValidationError("memory.tool_history identifiers must be unique")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MemoryState":
        raw = _as_mapping(value, "memory")
        _check_keys(
            raw,
            required={
                "decision_history",
                "successful_patterns",
                "failed_patterns",
                "rejected_hypotheses",
                "tool_history",
            },
            path="memory",
        )
        return cls(
            decision_history=tuple(raw["decision_history"]),
            successful_patterns=tuple(
                PatternRecord.from_dict(item) for item in raw["successful_patterns"]
            ),
            failed_patterns=tuple(
                PatternRecord.from_dict(item) for item in raw["failed_patterns"]
            ),
            rejected_hypotheses=tuple(raw["rejected_hypotheses"]),
            tool_history=tuple(ToolObservation.from_dict(item) for item in raw["tool_history"]),
        )


@dataclass(frozen=True, slots=True)
class DesignState(Serializable):
    task: TaskSpec
    evidence: EvidenceState
    hypotheses: tuple[Hypothesis, ...]
    candidates: CandidateState
    search: SearchState
    memory: MemoryState
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise StateValidationError(
                f"unsupported state schema_version {self.schema_version!r}; expected {SCHEMA_VERSION!r}"
            )
        hypothesis_ids = [item.id for item in self.hypotheses]
        if len(hypothesis_ids) != len(set(hypothesis_ids)):
            raise StateValidationError("hypothesis identifiers must be unique")
        known_evidence = self.evidence.evidence_ids
        for hypothesis in self.hypotheses:
            unknown = (
                set(hypothesis.supporting_evidence) | set(hypothesis.conflicting_evidence)
            ) - known_evidence
            if unknown:
                raise StateValidationError(
                    f"hypothesis {hypothesis.id!r} references unknown evidence: {sorted(unknown)}"
                )
        known_hypotheses = set(hypothesis_ids)
        from single_agent.modification_space import (
            expand_modification_terms,
        )
        allowed_generated_types = set(
            expand_modification_terms(self.task.hard_constraints.allowed_edit_types)
        )
        combined_allowed = any(
            str(item).strip().upper().replace("-", "_").replace(" ", "_")
            == "COMBINED_MODIFICATION"
            for item in self.task.hard_constraints.allowed_edit_types
        )
        for candidate in self.candidates.candidates:
            if candidate.hypothesis_id not in known_hypotheses:
                raise StateValidationError(
                    f"candidate {candidate.id!r} references unknown hypothesis {candidate.hypothesis_id!r}"
                )
            if candidate.edit_distance > self.task.hard_constraints.max_edits:
                raise StateValidationError(
                    f"candidate {candidate.id!r} exceeds task hard_constraints.max_edits"
                )
            if candidate.event_backed_input is not None:
                disallowed = _disallowed_event_backed_types(
                    candidate.event_backed_input,
                    self.task.hard_constraints.allowed_edit_types,
                )
            else:
                disallowed = []
                for operation in candidate.operations:
                    operation_type = operation.get("type")
                    if not isinstance(operation_type, str):
                        disallowed.append("INVALID_OPERATION_TYPE")
                        continue
                    if operation_type not in allowed_generated_types and not (
                        combined_allowed and len(candidate.operations) > 1
                    ):
                        disallowed.append(operation_type)
                disallowed = sorted(set(disallowed))
            if disallowed:
                raise StateValidationError(
                    f"candidate {candidate.id!r} uses disallowed edit types: {disallowed}"
                )
            forbidden = set(self.task.hard_constraints.forbidden_residues)
            introduced = sorted(
                {
                    edit.to_residue
                    for edit in candidate.edits
                    if edit.to_residue is not None and edit.to_residue in forbidden
                }
            )
            if introduced:
                raise StateValidationError(
                    f"candidate {candidate.id!r} introduces forbidden residues: {introduced}"
                )
        expected = _candidate_statistics(
            self.candidates.candidates,
            diversity=self.search.candidate_statistics.diversity,
            uncertainty=self.search.candidate_statistics.uncertainty,
        )
        actual = self.search.candidate_statistics
        if expected != actual:
            raise StateValidationError(
                "search.candidate_statistics is inconsistent with candidates; "
                "use DesignState.with_candidates() to reconcile it"
            )

    @classmethod
    def initial(
        cls,
        task: TaskSpec,
        *,
        max_iterations: int = 10,
        tool_call_budget: int = 50,
    ) -> "DesignState":
        return cls(
            task=task,
            evidence=EvidenceState(),
            hypotheses=(),
            candidates=CandidateState(),
            search=SearchState(
                iteration=0,
                budget=SearchBudget(max_iterations, max_iterations, tool_call_budget),
            ),
            memory=MemoryState(),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DesignState":
        raw = _as_mapping(value, "state")
        _check_keys(
            raw,
            required={
                "schema_version",
                "task",
                "evidence",
                "hypotheses",
                "candidates",
                "search",
                "memory",
            },
            path="state",
        )
        return cls(
            schema_version=raw["schema_version"],
            task=TaskSpec.from_dict(raw["task"]),
            evidence=EvidenceState.from_dict(raw["evidence"]),
            hypotheses=tuple(Hypothesis.from_dict(item) for item in raw["hypotheses"]),
            candidates=CandidateState.from_dict(raw["candidates"]),
            search=SearchState.from_dict(raw["search"]),
            memory=MemoryState.from_dict(raw["memory"]),
        )

    def fingerprint(self) -> str:
        payload = json.dumps(
            self.to_dict(), ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def with_evidence(self, evidence: EvidenceState) -> "DesignState":
        return replace(self, evidence=evidence)

    def with_hypotheses(self, hypotheses: Sequence[Hypothesis]) -> "DesignState":
        return replace(self, hypotheses=tuple(hypotheses))

    def with_candidates(
        self,
        candidates: Sequence[Candidate],
        *,
        diversity: float | None = None,
        uncertainty: float | None = None,
    ) -> "DesignState":
        current = self.search.candidate_statistics
        statistics = _candidate_statistics(
            tuple(candidates),
            diversity=current.diversity if diversity is None else diversity,
            uncertainty=current.uncertainty if uncertainty is None else uncertainty,
        )
        return replace(
            self,
            candidates=CandidateState(tuple(candidates)),
            search=replace(self.search, candidate_statistics=statistics),
        )

    def advance_iteration(
        self,
        improvement_from_last_round: float,
        *,
        stagnation_epsilon: float = 1e-9,
    ) -> "DesignState":
        if self.search.budget.remaining_iterations == 0:
            raise StateValidationError("cannot advance after iteration budget is exhausted")
        _nonnegative(stagnation_epsilon, "stagnation_epsilon")
        progress = ProgressState(
            improvement_from_last_round=improvement_from_last_round,
            stagnation_rounds=(
                self.search.progress.stagnation_rounds + 1
                if improvement_from_last_round <= stagnation_epsilon
                else 0
            ),
        )
        budget = replace(
            self.search.budget,
            remaining_iterations=self.search.budget.remaining_iterations - 1,
        )
        return replace(
            self,
            search=replace(
                self.search,
                iteration=self.search.iteration + 1,
                budget=budget,
                progress=progress,
            ),
        )

    def record_decision(self, decision: Mapping[str, Any]) -> "DesignState":
        snapshot = _as_mapping(decision, "decision")
        memory = replace(
            self.memory,
            decision_history=(*self.memory.decision_history, snapshot),
        )
        return replace(self, memory=memory)


def _disallowed_event_backed_types(
    payload: Mapping[str, Any], allowed_terms: Sequence[str]
) -> list[str]:
    """Validate event-only screening candidates against the unified type catalog."""

    from single_agent.modification_space import is_screening_type_allowed

    invalid: list[str] = []
    for item in payload["modification_events"]:
        name = item.get("normalized_name", item.get("normalized_modification_name", item.get("name")))
        macro = item.get("macro_category")
        if not isinstance(name, str) or not name.strip() or not isinstance(macro, str) or not macro.strip():
            invalid.append("INVALID_EVENT_METADATA")
            continue
        try:
            allowed = is_screening_type_allowed(
                name,
                macro,
                allowed_terms,
                composite=len(payload["modification_events"]) > 1,
            )
        except ValueError:
            allowed = False
        if not allowed:
            invalid.append(name)
    return sorted(set(invalid))


def _candidate_statistics(
    candidates: Sequence[Candidate],
    *,
    diversity: float,
    uncertainty: float,
    top_k: int = 5,
) -> CandidateStatistics:
    valid = [
        candidate
        for candidate in candidates
        if candidate.status is not CandidateStatus.INVALID and candidate.constraint_check.passed
    ]
    qualified = [
        candidate
        for candidate in valid
        if candidate.external_evaluation is not None and candidate.external_evaluation.qualified
    ]
    deltas = sorted(
        (
            candidate.objective_delta
            for candidate in valid
            if candidate.objective_delta is not None
        ),
        reverse=True,
    )
    best = deltas[0] if deltas else 0.0
    mean_top = sum(deltas[:top_k]) / min(len(deltas), top_k) if deltas else 0.0
    return CandidateStatistics(
        num_generated=len(candidates),
        num_valid=len(valid),
        num_qualified=len(qualified),
        best_objective_delta=best,
        mean_top_k_score=mean_top,
        diversity=diversity,
        uncertainty=uncertainty,
    )


class StateStore:
    """Load and atomically persist complete design-state snapshots."""

    @staticmethod
    def load(path: str | Path) -> DesignState:
        source = Path(path)
        with source.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        return DesignState.from_dict(value)

    @staticmethod
    def save(path: str | Path, state: DesignState) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                json.dump(state.to_dict(), handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, target)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
