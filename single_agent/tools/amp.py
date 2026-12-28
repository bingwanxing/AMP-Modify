"""Native AMP tools composed from the shared AMP generation contracts."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from generation.combiner import (
    CombinationValidationError,
    candidate_id as generated_candidate_id,
    normalize_operations,
    operation_semantic_fingerprint,
)
from generation.modification_events import modification_event_from_operation
from generation.renderer import render_combined_display_sequence
from knowledge.retrieval import SQLiteEvidenceProvider
from single_agent.dynamic_budget import DynamicBudgetAllocator, DynamicBudgetConfig
from single_agent.planner import PlannerAction, PlannerOutput
from single_agent.state import Candidate, CandidateStatus, ConstraintCheck, DesignState, Edit
from single_agent.modification_space import (
    ExecutableGenerationConstraints,
    ModificationSpaceError,
    compile_generation_constraints,
    enumerate_operations,
    event_name_for_operation,
    expand_modification_terms,
    expand_screening_terms,
    operation_to_edit,
)
from smiles.compiler import CandidateStructureCompiler, StructureCompilationError
from single_agent.tools.jiayifilter import (
    MODEL_METHOD,
    PAIR_DIRECTIONS,
    PAIR_QUALIFICATION_RULE,
    CandidateScreeningBackend,
    JiayiFilterError,
    JiayiFilterScreeningBackend,
    pair_effect_direction,
)


AMP_TOOL_NAMES = (
    "analyze_sequence",
    "knowledge_retrieval",
    "generate_candidates",
    "check_constraints",
    "evaluate_candidates",
)

_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")
_HYDROPATHY = {
    "A": 1.8,
    "C": 2.5,
    "D": -3.5,
    "E": -3.5,
    "F": 2.8,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "K": -3.9,
    "L": 3.8,
    "M": 1.9,
    "N": -3.5,
    "P": -1.6,
    "Q": -3.5,
    "R": -4.5,
    "S": -0.8,
    "T": -0.7,
    "V": 4.2,
    "W": -0.9,
    "Y": -1.3,
}
_CATIONIC = frozenset("KRH")
_ANIONIC = frozenset("DE")
_HYDROPHOBIC = frozenset("AVILMFWYC")


class ToolExecutionError(RuntimeError):
    """Raised for an invalid native-tool request or result."""


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Standard context passed to every native tool invocation."""

    state: DesignState
    decision: PlannerOutput
    active_hypothesis_id: str | None = None
    candidates: tuple[Candidate, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolResult:
    """JSON-compatible result plus an auditable summary of the tool query."""

    name: str
    status: str
    query: Mapping[str, Any]
    payload: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "query": dict(self.query),
            "payload": dict(self.payload),
        }


class AmpTool(Protocol):
    name: str

    def run(self, context: ToolContext) -> ToolResult: ...


class AmpToolRegistry:
    """Small local registry with no ambient imports or external dispatch."""

    def __init__(self, tools: Sequence[AmpTool]) -> None:
        by_name = {tool.name: tool for tool in tools}
        if set(by_name) != set(AMP_TOOL_NAMES) or len(by_name) != len(tools):
            raise ValueError(f"native AMP tools must be exactly {list(AMP_TOOL_NAMES)}")
        self._tools = by_name

    def execute(self, name: str, context: ToolContext) -> ToolResult:
        try:
            tool = self._tools[name]
        except KeyError as exc:
            raise ToolExecutionError(f"unknown native AMP tool: {name}") from exc
        result = tool.run(context)
        if result.name != name:
            raise ToolExecutionError(f"tool {name} returned a result for {result.name}")
        return result


def build_amp_tool_registry(
    *,
    screening_backend: "CandidateScreeningBackend | None" = None,
    knowledge_provider: Any | None = None,
    knowledge_database: Path | None = None,
    budget_config: DynamicBudgetConfig | None = None,
) -> AmpToolRegistry:
    """Create the native registry on the shared generation/knowledge/screening contracts."""
    return AmpToolRegistry(
        (
            SequenceAnalysisTool(),
            MatchedPairKnowledgeTool(
                provider=knowledge_provider,
                database_path=knowledge_database,
            ),
            CandidateGenerationTool(budget_config=budget_config),
            ConstraintCheckingTool(),
            FullModificationScreeningTool(screening_backend),
        )
    )


class SequenceAnalysisTool:
    name = "analyze_sequence"

    def run(self, context: ToolContext) -> ToolResult:
        sequence = context.state.task.source_sequence
        descriptors = _sequence_descriptors(sequence)
        annotations: list[dict[str, Any]] = []
        if descriptors["net_charge_ph7_approx"] < 2.0:
            annotations.append(
                {
                    "id": _stable_id("annotation", sequence, "low_charge"),
                    "region": "WHOLE_SEQUENCE",
                    "feature": "low_cationic_charge_for_amp_baseline",
                    "confidence": 0.8,
                }
            )
        if descriptors["hydrophobic_fraction"] > 0.6:
            annotations.append(
                {
                    "id": _stable_id("annotation", sequence, "high_hydrophobicity"),
                    "region": "WHOLE_SEQUENCE",
                    "feature": "high_hydrophobic_fraction_requires_safety_attention",
                    "confidence": 0.75,
                }
            )
        return ToolResult(
            name=self.name,
            status="SUCCESS",
            query={"sequence": sequence},
            payload={"descriptors": descriptors, "annotations": annotations},
        )


class MatchedPairKnowledgeTool:
    """Retrieve operation-specific EvidenceBundles from the versioned matched-pair store."""

    name = "knowledge_retrieval"

    def __init__(
        self,
        *,
        provider: Any | None = None,
        database_path: Path | None = None,
    ) -> None:
        self._provider = provider
        self.database_path = database_path

    def _resolve_provider(self) -> Any:
        if self._provider is not None:
            return self._provider
        project_root = Path(__file__).resolve().parents[2]
        configured = os.environ.get("AMP_KNOWLEDGE_DATABASE")
        path = self.database_path or Path(
            configured
            if configured
            else project_root / "artifacts" / "knowledge" / "v1.0.0" / "amp_matched_pairs.sqlite"
        )
        if not path.is_file():
            raise ToolExecutionError(
                "matched-pair knowledge database is unavailable: "
                f"{path}. Build it with './run_knowledge.sh build' or set AMP_KNOWLEDGE_DATABASE."
            )
        self._provider = SQLiteEvidenceProvider(path)
        return self._provider

    def run(self, context: ToolContext) -> ToolResult:
        strategy_terms = (
            context.decision.edit_strategy.edit_types
            or context.state.task.hard_constraints.allowed_edit_types
        )
        try:
            screening_names = expand_screening_terms(strategy_terms)
            automatic_types = expand_modification_terms(strategy_terms)
        except ModificationSpaceError as exc:
            raise ToolExecutionError(f"cannot construct knowledge retrieval space: {exc}") from exc
        constraints: ExecutableGenerationConstraints | None = None
        if automatic_types:
            try:
                constraints = compile_generation_constraints(context.state, context.decision.edit_strategy)
            except ModificationSpaceError as exc:
                raise ToolExecutionError(f"cannot construct knowledge retrieval space: {exc}") from exc
        provider = self._resolve_provider()
        bundles: dict[str, dict[str, Any]] = {}
        evidence: list[dict[str, Any]] = []
        for modification_type in constraints.modification_types if constraints else ():
            legal_space = constraints.context["applicable_modifications"][modification_type]
            query = {
                "parent_sequence": context.state.task.source_sequence,
                "modification_type": modification_type,
                "target_family": context.state.task.target_family,
                "target_species": None,
                "assay_context": None,
                "legal_space": legal_space,
                "objectives": constraints.request["design_objective"]["objectives"],
                "exclude_evidence_ids": [],
                "knowledge_version": None,
            }
            try:
                bundle = provider.build_bundle(query)
            except (OSError, RuntimeError, ValueError) as exc:
                raise ToolExecutionError(
                    f"matched-pair retrieval failed for {modification_type}: {type(exc).__name__}: {exc}"
                ) from exc
            bundles[modification_type] = bundle
            prior = bundle["modification_prior"]
            median = prior["median_delta_log2_mic"]
            support = "support" if median is not None and median <= 0 else "conflict"
            confidence = min(
                1.0,
                0.2
                + 0.1 * min(int(prior["pair_effect_count"]), 5)
                + 0.5 * float(prior["mean_direction_consistency"] or 0.0),
            )
            evidence.append(
                {
                    "id": f"matched_pair:{modification_type}:{bundle['bundle_hash'][:16]}",
                    "claim": (
                        f"Matched-pair retrieval for {modification_type}: "
                        f"coverage={bundle['coverage']['status']}; "
                        f"pair_effects={prior['pair_effect_count']}; "
                        f"median_delta_log2_mic={median}."
                    ),
                    "source": f"matched_pair_knowledge:{bundle['knowledge_version']}",
                    "support": support,
                    "confidence": round(confidence, 6),
                }
            )
        retrieved_events = {event_name_for_operation(item) for item in bundles}
        event_backed_only = [item for item in screening_names if item not in retrieved_events]
        return ToolResult(
            name=self.name,
            status="SUCCESS",
            query={
                "sequence": context.state.task.source_sequence,
                "target_family": context.state.task.target_family,
                "generation_constraints": (
                    _constraints_summary(constraints)
                    if constraints is not None
                    else _event_backed_constraints_summary(screening_names)
                ),
            },
            payload={
                "knowledge_version": next(
                    (bundle.get("knowledge_version") for bundle in bundles.values()), None
                ),
                "evidence": evidence,
                "bundles": bundles,
                "coverage_gaps": [
                    {
                        "modification_type": item,
                        "reason": "EVENT_BACKED_STRUCTURE_REQUIRED_OR_NO_MATCHED_PAIR_OPERATION",
                    }
                    for item in event_backed_only
                ],
            },
        )


class CandidateGenerationTool:
    """Enumerate legal normalized AMP modification operations under Planner constraints."""

    name = "generate_candidates"

    def __init__(self, *, budget_config: DynamicBudgetConfig | None = None) -> None:
        self.budget_config = budget_config

    def run(self, context: ToolContext) -> ToolResult:
        state = context.state
        decision = context.decision
        if decision.action not in {
            PlannerAction.GENERATE,
            PlannerAction.REFINE,
            PlannerAction.DIVERSIFY,
        }:
            raise ToolExecutionError(f"{self.name} cannot execute action {decision.action.value}")
        hypothesis_id = context.active_hypothesis_id
        if hypothesis_id is None:
            raise ToolExecutionError("candidate generation requires an active hypothesis")
        parent_context = state.task.parent_chemical_context
        if parent_context is not None and not parent_context.automatically_extendable:
            raise ToolExecutionError(
                "parent_chemical_context has no reconstruction_operations; "
                "automatic generation requires caller-supplied complete candidate structures"
            )
        source = _source_candidate(state, decision)
        requested_source_id = source.id if source is not None else None
        base_operations = list(source.operations) if source is not None else []
        parent_structure_key = _parent_structure_key(state)
        try:
            allocator = DynamicBudgetAllocator(self.budget_config)
            allocation = allocator.allocate(
                state,
                requested_slots=decision.generation_budget,
                action=decision.action.value,
                strategy=decision.edit_strategy,
                source_candidate=source,
            )
            constraints = allocator.generation_constraints(state, decision.edit_strategy)
            operations = enumerate_operations(constraints)
        except ModificationSpaceError as exc:
            raise ToolExecutionError(f"cannot compile Planner generation strategy: {exc}") from exc
        if len(base_operations) >= state.task.hard_constraints.max_edits:
            return ToolResult(
                name=self.name,
                status="NO_CAPACITY",
                query={
                    "mode": decision.action.value,
                    "source_candidate_id": source.id if source else None,
                    "generation_budget": decision.generation_budget,
                    "excluded_pattern_count": 0,
                    "generation_constraints": _constraints_summary(constraints),
                    "dynamic_budget_allocation": allocation.to_dict(),
                    "type_quota_delivery": {item: 0 for item in allocation.type_quotas},
                },
                payload={"candidates": [], "reason": "max_edits_reached"},
            )
        # Re-emitting an existing signature cannot expand the persisted candidate pool.
        # Apply this to every generation action so bounded multi-round searches make
        # monotonic progress, while DIVERSIFY still controls the Planner strategy.
        excluded = _existing_operation_signatures(state)
        evidence_bundles = _latest_knowledge_bundles(state)
        structure_compiler = CandidateStructureCompiler()
        candidates: list[dict[str, Any]] = []
        quotas = dict(allocation.type_quotas)
        per_type_counts = {item: 0 for item in quotas}
        projected_type_counts = allocator._generated_type_counts(state, allocation.available_types)
        candidate_type_delivery = {item: 0 for item in allocation.available_types}
        type_share_enforced = not bool(
            set(allocation.exceptions)
            & {"user_type_constraint", "legal_space_exhausted", "other_types_exhausted"}
        )

        if source is not None and type_share_enforced:
            source_types = tuple(
                dict.fromkeys(str(item["type"]) for item in source.operations)
            )
            if any(
                projected_type_counts.get(item, 0) >= allocation.max_type_slots
                for item in source_types
            ):
                fallback = _uncapped_refinement_source(
                    state,
                    allocation,
                    projected_type_counts,
                )
                if fallback is not None:
                    source = fallback
                    base_operations = list(source.operations)
        # Balance operation complexity, sequence region, physicochemical
        # background, and positive-signal controls before quota truncation.
        ordered_operations = allocator.order_operations_within_type(
            state,
            operations,
            allocation.type_order,
        )
        for operation in ordered_operations:
            operation_type = str(operation["type"])
            if operation_type in quotas and per_type_counts[operation_type] >= quotas[operation_type]:
                continue
            try:
                candidate_operations = normalize_operations(
                    _validator(),
                    state.task.source_sequence,
                    [*base_operations, operation],
                    min_operations=1,
                    max_operations=state.task.hard_constraints.max_edits,
                )
            except CombinationValidationError:
                continue
            candidate_types = tuple(
                dict.fromkeys(str(item["type"]) for item in candidate_operations)
            )
            if type_share_enforced and any(
                projected_type_counts.get(item, 0) >= allocation.max_type_slots
                for item in candidate_types
            ):
                continue
            signature = operation_semantic_fingerprint(candidate_operations)
            if signature in excluded:
                continue
            identity: Any = (
                candidate_operations[0]
                if len(candidate_operations) == 1
                else candidate_operations
            )
            if parent_context is not None:
                try:
                    structure_compiler.compile_with_parent_context(
                        state.task.source_sequence,
                        candidate_operations,
                        parent_context.to_dict(),
                    )
                except StructureCompilationError:
                    continue
            display_sequence = render_combined_display_sequence(
                state.task.source_sequence, candidate_operations
            )
            events = [modification_event_from_operation(item) for item in candidate_operations]
            selected_bundle = evidence_bundles.get(operation["type"])
            candidate = Candidate(
                id=generated_candidate_id(
                    state.task.source_sequence,
                    identity,
                    parent_structure_key=parent_structure_key,
                ),
                sequence=CandidateStructureCompiler.substituted_sequence(state.task.source_sequence, candidate_operations),
                parent=state.task.source_sequence,
                edits=tuple(
                    Edit.from_dict(operation_to_edit(item, len(state.task.source_sequence)))
                    for item in candidate_operations
                ),
                hypothesis_id=hypothesis_id,
                rationale=decision.reason,
                constraint_check=ConstraintCheck(passed=True),
                tool_predictions={
                    "generator": "deterministic_modification_space_v1",
                    "display_sequence": display_sequence,
                    "modification_events": events,
                    "generation_constraints": _constraints_summary(constraints),
                    "evidence_bundle_hash": (
                        selected_bundle.get("bundle_hash") if selected_bundle else None
                    ),
                },
                external_evaluation=None,
                objective_delta=None,
                edit_distance=len(candidate_operations),
                status=CandidateStatus.GENERATED,
                operations=tuple(candidate_operations),
            )
            candidates.append(candidate.to_dict())
            for candidate_type in candidate_types:
                if candidate_type in projected_type_counts:
                    projected_type_counts[candidate_type] += 1
                    candidate_type_delivery[candidate_type] += 1
            if operation_type in per_type_counts:
                per_type_counts[operation_type] += 1
            if len(candidates) >= decision.generation_budget:
                break
        return ToolResult(
            name=self.name,
            status="SUCCESS" if candidates else "NO_CANDIDATES",
            query={
                "mode": decision.action.value,
                "source_candidate_id": source.id if source else None,
                "requested_source_candidate_id": requested_source_id,
                "generation_budget": decision.generation_budget,
                "excluded_pattern_count": len(excluded),
                "generation_constraints": _constraints_summary(constraints),
                "dynamic_budget_allocation": allocation.to_dict(),
                "type_quota_delivery": per_type_counts,
                "candidate_type_delivery": candidate_type_delivery,
            },
            payload={"candidates": candidates},
        )


class ConstraintCheckingTool:
    name = "check_constraints"

    def run(self, context: ToolContext) -> ToolResult:
        checks: list[dict[str, Any]] = []
        for candidate in context.candidates:
            violations = _candidate_violations(context.state, candidate)
            checks.append(
                {
                    "candidate_id": candidate.id,
                    "passed": not violations,
                    "violations": violations,
                }
            )
        return ToolResult(
            name=self.name,
            status="SUCCESS",
            query={"candidate_count": len(context.candidates)},
            payload={"checks": checks},
        )


class FullModificationScreeningTool:
    """Screen every candidate with the frozen Ours-v8 Table B model."""

    name = "evaluate_candidates"

    def __init__(self, backend: CandidateScreeningBackend | None = None) -> None:
        self.backend = backend or JiayiFilterScreeningBackend()

    def run(self, context: ToolContext) -> ToolResult:
        candidates = tuple(item for item in context.candidates if item.constraint_check.passed)
        try:
            evaluations = self.backend.evaluate(context.state, candidates)
        except ToolExecutionError:
            raise
        except Exception as exc:
            raise ToolExecutionError(str(exc)) from exc
        _validate_evaluations(context.state, candidates, evaluations)
        evaluations = sorted(
            (dict(item) for item in evaluations),
            key=lambda item: (-float(item["objective_delta"]), item["candidate_id"]),
        )
        for rank, item in enumerate(evaluations, start=1):
            item["rank"] = rank
        return ToolResult(
            name=self.name,
            status="SUCCESS",
            query={
                "candidate_count": len(candidates),
                "method": MODEL_METHOD,
                "target_family": context.state.task.target_family,
            },
            payload={"evaluations": evaluations},
        )


def _sequence_descriptors(sequence: str) -> dict[str, float | int]:
    if not sequence or any(item not in _RESIDUES for item in sequence):
        raise ToolExecutionError("native AMP tools require a standard amino-acid sequence")
    length = len(sequence)
    net_charge = (
        sequence.count("K")
        + sequence.count("R")
        + 0.1 * sequence.count("H")
        - sequence.count("D")
        - sequence.count("E")
    )
    hydropathy = sum(_HYDROPATHY[item] for item in sequence) / length
    return {
        "length": length,
        "net_charge_ph7_approx": round(net_charge, 4),
        "hydrophobic_fraction": round(sum(item in _HYDROPHOBIC for item in sequence) / length, 4),
        "mean_hydropathy_kyte_doolittle": round(hydropathy, 4),
        "cationic_fraction": round(sum(item in _CATIONIC for item in sequence) / length, 4),
    }


def _source_candidate(state: DesignState, decision: PlannerOutput) -> Candidate | None:
    source_id = decision.edit_strategy.source_candidate_id
    if decision.action is not PlannerAction.REFINE:
        return None
    if source_id is None:
        raise ToolExecutionError("REFINE requires source_candidate_id")
    for candidate in state.candidates.candidates:
        if candidate.id == source_id:
            return candidate
    raise ToolExecutionError(f"REFINE source candidate is unavailable: {source_id}")

def _uncapped_refinement_source(
    state: DesignState,
    allocation: Any,
    projected_type_counts: Mapping[str, int],
) -> Candidate | None:
    any_evaluated = any(
        candidate.external_evaluation is not None
        for candidate in state.candidates.candidates
    )
    candidates: list[Candidate] = []
    for candidate in state.candidates.candidates:
        if (
            not candidate.constraint_check.passed
            or not candidate.operations
            or len(candidate.operations) >= state.task.hard_constraints.max_edits
        ):
            continue
        if any_evaluated and candidate.external_evaluation is None:
            continue
        candidate_types = tuple(
            dict.fromkeys(str(item["type"]) for item in candidate.operations)
        )
        if any(
            projected_type_counts.get(item, 0) >= allocation.max_type_slots
            for item in candidate_types
        ):
            continue
        candidates.append(candidate)
    return min(
        candidates,
        key=lambda candidate: (
            -int(candidate.external_evaluation.qualified) if candidate.external_evaluation is not None else 0,
            -float(candidate.objective_delta or 0.0),
            len(candidate.operations),
            candidate.id,
        ),
        default=None,
    )


def _existing_operation_signatures(state: DesignState) -> set[str]:
    return {
        operation_semantic_fingerprint(list(candidate.operations))
        for candidate in state.candidates.candidates
        if candidate.operations
    }


def _candidate_violations(state: DesignState, candidate: Candidate) -> list[str]:
    constraints = state.task.hard_constraints
    violations: list[str] = []
    if candidate.parent != state.task.source_sequence:
        violations.append("PARENT_SEQUENCE_MISMATCH")
    expected_edit_count = (
        len(candidate.event_backed_input["modification_events"])
        if candidate.event_backed_input is not None
        else len(candidate.operations)
    )
    if candidate.edit_distance != expected_edit_count or candidate.edit_distance > constraints.max_edits:
        violations.append("EDIT_BUDGET_EXCEEDED")
    if not constraints.length_range[0] <= len(state.task.source_sequence) <= constraints.length_range[1]:
        violations.append("LENGTH_OUT_OF_RANGE")
    if any(item not in _RESIDUES for item in candidate.sequence):
        violations.append("NONSTANDARD_RESIDUE")
    if candidate.sequence != CandidateStructureCompiler.substituted_sequence(state.task.source_sequence, candidate.operations):
        violations.append("LOGICAL_SEQUENCE_MISMATCH")
    if candidate.event_backed_input is not None:
        if candidate.operations:
            violations.append("EVENT_BACKED_WITH_OPERATIONS")
        return list(dict.fromkeys(violations))
    try:
        normalized = normalize_operations(
            _validator(),
            state.task.source_sequence,
            list(candidate.operations),
            min_operations=1,
            max_operations=constraints.max_edits,
        )
        identity: Any = normalized[0] if len(normalized) == 1 else normalized
        if candidate.id != generated_candidate_id(
            state.task.source_sequence,
            identity,
            parent_structure_key=_parent_structure_key(state),
        ):
            violations.append("CANDIDATE_ID_MISMATCH")
        allowed = set(expand_modification_terms(constraints.allowed_edit_types))
        disallowed = sorted({item["type"] for item in normalized} - allowed)
        if disallowed:
            violations.append("DISALLOWED_MODIFICATION_TYPE")
        if tuple(normalized) != candidate.operations:
            violations.append("NONNORMALIZED_OPERATIONS")
    except (CombinationValidationError, KeyError, TypeError, ValueError):
        violations.append("INVALID_MODIFICATION_OPERATIONS")
    return list(dict.fromkeys(violations))


def _validator():
    from generation.validator import GenerationRuleValidator

    return GenerationRuleValidator()


def _parent_structure_key(state: DesignState) -> str | None:
    context = state.task.parent_chemical_context
    if context is None:
        return None
    try:
        declared, _ = CandidateStructureCompiler().validate_parent_chemical_context(
            state.task.source_sequence,
            context.to_dict(),
        )
    except StructureCompilationError as exc:
        raise ToolExecutionError(
            f"invalid parent_chemical_context: {exc.code}: {exc}"
        ) from exc
    return declared.structure_key


def _constraints_summary(constraints: ExecutableGenerationConstraints) -> dict[str, Any]:
    return {
        "modification_types": list(constraints.modification_types),
        "include_regions": list(constraints.include_regions),
        "exclude_regions": list(constraints.exclude_regions),
        "protected_positions": list(constraints.protected_positions),
        "rule_version": constraints.context["rule_version"],
    }


def _event_backed_constraints_summary(screening_names: Sequence[str]) -> dict[str, Any]:
    return {
        "modification_types": [],
        "screening_types": list(screening_names),
        "mode": "EVENT_BACKED_ONLY",
        "requires": ["isomeric_smiles", "modification_events"],
    }


def _latest_knowledge_bundles(state: DesignState) -> Mapping[str, Mapping[str, Any]]:
    for observation in reversed(state.evidence.tool_observations):
        if observation.tool != "knowledge_retrieval" or not isinstance(observation.result, Mapping):
            continue
        bundles = observation.result.get("bundles")
        if isinstance(bundles, Mapping):
            return bundles
    return {}


def _screening_candidate(candidate: Candidate) -> dict[str, Any]:
    if candidate.event_backed_input is not None:
        payload = dict(candidate.event_backed_input)
        payload["candidate_id"] = candidate.id
        payload["parent_sequence"] = candidate.parent
        return payload
    display = candidate.tool_predictions.get("display_sequence")
    if not isinstance(display, str) or not display:
        display = render_combined_display_sequence(candidate.parent, list(candidate.operations))
    payload: dict[str, Any] = {
        "candidate_id": candidate.id,
        "parent_sequence": candidate.parent,
        "display_sequence": display,
    }
    if len(candidate.operations) == 1:
        payload["operation"] = dict(candidate.operations[0])
    else:
        payload["operations"] = [dict(item) for item in candidate.operations]
    return payload


def _validate_evaluations(
    state: DesignState,
    candidates: Sequence[Candidate],
    evaluations: Sequence[Mapping[str, Any]],
) -> None:
    expected = {candidate.id for candidate in candidates}
    actual = {
        item.get("candidate_id")
        for item in evaluations
        if isinstance(item, Mapping) and isinstance(item.get("candidate_id"), str)
    }
    if actual != expected or len(evaluations) != len(actual):
        raise ToolExecutionError(
            "Jiayifilter must return exactly one evaluation for every constraint-valid candidate"
        )
    required = {
        "candidate_id",
        "target_score",
        "objective_delta",
        "secondary_scores",
        "uncertainty",
        "qualified",
        "effect_direction",
        "qualification_rule",
        "screening_method",
    }
    for item in evaluations:
        if not isinstance(item, Mapping) or not required.issubset(item):
            raise ToolExecutionError("Jiayifilter returned an incomplete evaluation")
        try:
            effect_direction = pair_effect_direction(item["secondary_scores"])
        except (JiayiFilterError, TypeError, ValueError) as exc:
            raise ToolExecutionError(str(exc)) from exc
        if item["effect_direction"] not in PAIR_DIRECTIONS:
            raise ToolExecutionError("Jiayifilter returned an invalid effect_direction")
        if item["effect_direction"] != effect_direction:
            raise ToolExecutionError(
                "Jiayifilter effect_direction does not match the full pair-probability argmax"
            )
        if item["qualification_rule"] != PAIR_QUALIFICATION_RULE:
            raise ToolExecutionError("Jiayifilter returned an unsupported qualification rule")
        expected_qualified = effect_direction == state.task.objective.direction.value
        if item["qualified"] is not expected_qualified:
            raise ToolExecutionError(
                "Jiayifilter qualified flag does not match the pair-argmax task direction"
            )


def _stable_id(prefix: str, sequence: str, rule: str) -> str:
    digest = hashlib.sha256(f"{prefix}:{sequence}:{rule}".encode("ascii")).hexdigest()[:20]
    return f"{prefix}:{rule}:{digest}"
