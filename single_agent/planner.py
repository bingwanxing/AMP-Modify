"""Planner contracts and a deterministic scientific-search baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from single_agent.state import (
    Candidate,
    DesignState,
    Hypothesis,
    HypothesisStatus,
    Serializable,
    StateValidationError,
    _as_mapping,
    _check_keys,
    _enum,
    _nonempty,
    _probability,
    _unique_nonempty,
)


class PlannerAction(str, Enum):
    ANALYZE = "ANALYZE"
    REANALYZE = "REANALYZE"
    GENERATE = "GENERATE"
    REFINE = "REFINE"
    DIVERSIFY = "DIVERSIFY"
    VERIFY = "VERIFY"
    STOP = "STOP"


class HypothesisUpdateKind(str, Enum):
    NONE = "NONE"
    CREATE = "CREATE"
    SUPPORT = "SUPPORT"
    PARTIALLY_REJECT = "PARTIALLY_REJECT"
    REVISE = "REVISE"
    REJECT = "REJECT"
    EXPLORE_ALTERNATIVE = "EXPLORE_ALTERNATIVE"


@dataclass(frozen=True, slots=True)
class ToolRequest(Serializable):
    name: str
    purpose: str
    arguments: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.name, "tool_request.name")
        _nonempty(self.purpose, "tool_request.purpose")
        object.__setattr__(
            self, "arguments", _as_mapping(self.arguments, "tool_request.arguments")
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ToolRequest":
        raw = _as_mapping(value, "tool_request")
        _check_keys(raw, required={"name", "purpose", "arguments"}, path="tool_request")
        return cls(**raw)


_ACTION_TOOL_NAMES: dict[PlannerAction, tuple[str, ...]] = {
    PlannerAction.ANALYZE: ("analyze_sequence", "knowledge_retrieval"),
    PlannerAction.REANALYZE: ("analyze_sequence", "knowledge_retrieval"),
    PlannerAction.GENERATE: (
        "generate_candidates",
        "check_constraints",
        "evaluate_candidates",
    ),
    PlannerAction.REFINE: (
        "generate_candidates",
        "check_constraints",
        "evaluate_candidates",
    ),
    PlannerAction.DIVERSIFY: (
        "generate_candidates",
        "check_constraints",
        "evaluate_candidates",
    ),
    PlannerAction.VERIFY: ("evaluate_candidates",),
    PlannerAction.STOP: (),
}


def required_tool_names(action: PlannerAction) -> tuple[str, ...]:
    """The dependency-ordered native workflow for one Planner action."""

    return _ACTION_TOOL_NAMES[action]


def required_tool_requests(action: PlannerAction) -> tuple[ToolRequest, ...]:
    return tuple(
        ToolRequest(
            name,
            f"Execute the required {name} stage for {action.value}.",
            {"action": action.value},
        )
        for name in required_tool_names(action)
    )


def candidate_pair_effect_direction(candidate: Candidate) -> str | None:
    """Recover the Jiayifilter pair argmax from a candidate's full probabilities."""

    if candidate.external_evaluation is None:
        return None
    directions = ("improve", "neutral", "worsen")
    scores = candidate.external_evaluation.secondary_scores
    keys = tuple(f"pair_{direction}_probability" for direction in directions)
    if all(key in scores for key in keys):
        return directions[max(range(len(keys)), key=lambda index: scores[keys[index]])]
    screening = candidate.tool_predictions.get("screening")
    if isinstance(screening, Mapping) and screening.get("effect_direction") in directions:
        return str(screening["effect_direction"])
    return None


@dataclass(frozen=True, slots=True)
class HypothesisUpdate(Serializable):
    kind: HypothesisUpdateKind
    hypothesis_id: str | None
    rationale: str
    requested_status: HypothesisStatus | None = None

    def __post_init__(self) -> None:
        _nonempty(self.rationale, "hypothesis_update.rationale")
        if self.hypothesis_id is not None:
            _nonempty(self.hypothesis_id, "hypothesis_update.hypothesis_id")
        needs_existing = self.kind in {
            HypothesisUpdateKind.SUPPORT,
            HypothesisUpdateKind.PARTIALLY_REJECT,
            HypothesisUpdateKind.REVISE,
            HypothesisUpdateKind.REJECT,
        }
        if needs_existing and self.hypothesis_id is None:
            raise StateValidationError(
                f"hypothesis_update kind {self.kind.value} requires hypothesis_id"
            )
        if self.kind is HypothesisUpdateKind.NONE and self.requested_status is not None:
            raise StateValidationError("NONE hypothesis update cannot request a status")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "HypothesisUpdate":
        raw = _as_mapping(value, "hypothesis_update")
        _check_keys(
            raw,
            required={"kind", "hypothesis_id", "rationale", "requested_status"},
            path="hypothesis_update",
        )
        return cls(
            kind=_enum(HypothesisUpdateKind, raw["kind"], "hypothesis_update.kind"),
            hypothesis_id=raw["hypothesis_id"],
            rationale=raw["rationale"],
            requested_status=(
                _enum(
                    HypothesisStatus,
                    raw["requested_status"],
                    "hypothesis_update.requested_status",
                )
                if raw["requested_status"] is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class EditStrategy(Serializable):
    source_candidate_id: str | None = None
    regions: tuple[Any, ...] = ()
    edit_types: tuple[str, ...] = ()
    property_direction: Mapping[str, str] = field(default_factory=dict)
    preserve_patterns: tuple[str, ...] = ()
    avoid_patterns: tuple[str, ...] = ()
    explore_patterns: tuple[str, ...] = field(default=(), metadata={"json_name": "explore"})
    exclude_regions: tuple[str, ...] = ()
    protected_positions: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.source_candidate_id is not None:
            _nonempty(self.source_candidate_id, "edit_strategy.source_candidate_id")
        _unique_nonempty(self.edit_types, "edit_strategy.edit_types")
        _unique_nonempty(self.preserve_patterns, "edit_strategy.preserve_patterns")
        _unique_nonempty(self.avoid_patterns, "edit_strategy.avoid_patterns")
        _unique_nonempty(self.explore_patterns, "edit_strategy.explore")
        try:
            from single_agent.modification_space import validate_regions

            validate_regions(self.regions, field="edit_strategy.regions")
            validate_regions(self.exclude_regions, field="edit_strategy.exclude_regions")
        except ValueError as exc:
            raise StateValidationError(str(exc)) from exc
        if len(self.protected_positions) != len(set(self.protected_positions)):
            raise StateValidationError("edit_strategy.protected_positions must not contain duplicates")
        for index, position in enumerate(self.protected_positions):
            if isinstance(position, bool) or not isinstance(position, int) or position < 1:
                raise StateValidationError(
                    f"edit_strategy.protected_positions[{index}] must be a positive integer"
                )
        object.__setattr__(
            self,
            "property_direction",
            _as_mapping(self.property_direction, "edit_strategy.property_direction"),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "EditStrategy":
        raw = _as_mapping(value, "edit_strategy")
        _check_keys(
            raw,
            required={
                "source_candidate_id",
                "regions",
                "edit_types",
                "property_direction",
                "preserve_patterns",
                "avoid_patterns",
                "explore",
                "exclude_regions",
                "protected_positions",
            },
            path="edit_strategy",
        )
        return cls(
            source_candidate_id=raw["source_candidate_id"],
            regions=tuple(raw["regions"]),
            edit_types=tuple(raw["edit_types"]),
            property_direction=raw["property_direction"],
            preserve_patterns=tuple(raw["preserve_patterns"]),
            avoid_patterns=tuple(raw["avoid_patterns"]),
            explore_patterns=tuple(raw["explore"]),
            exclude_regions=tuple(raw["exclude_regions"]),
            protected_positions=tuple(raw["protected_positions"]),
        )


@dataclass(frozen=True, slots=True)
class SelectionPolicy(Serializable):
    min_qualified_candidates: int
    diversity_threshold: float
    max_uncertainty: float
    require_constraint_pass: bool
    criteria: Mapping[str, bool]

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_qualified_candidates, bool)
            or not isinstance(self.min_qualified_candidates, int)
            or self.min_qualified_candidates < 1
        ):
            raise StateValidationError(
                "selection_policy.min_qualified_candidates must be a positive integer"
            )
        _probability(self.diversity_threshold, "selection_policy.diversity_threshold")
        _probability(self.max_uncertainty, "selection_policy.max_uncertainty")
        if not isinstance(self.require_constraint_pass, bool):
            raise StateValidationError("selection_policy.require_constraint_pass must be boolean")
        copied = _as_mapping(self.criteria, "selection_policy.criteria")
        expected_keys = {
            "evidence_sufficient",
            "quantity_sufficient",
            "diversity_sufficient",
            "uncertainty_acceptable",
            "progressing",
        }
        if set(copied) != expected_keys or not all(
            isinstance(value, bool) for value in copied.values()
        ):
            raise StateValidationError(
                f"selection_policy.criteria must contain boolean keys {sorted(expected_keys)}"
            )
        object.__setattr__(self, "criteria", copied)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SelectionPolicy":
        raw = _as_mapping(value, "selection_policy")
        _check_keys(
            raw,
            required={
                "min_qualified_candidates",
                "diversity_threshold",
                "max_uncertainty",
                "require_constraint_pass",
                "criteria",
            },
            path="selection_policy",
        )
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class PlannerOutput(Serializable):
    action: PlannerAction
    reason: str
    active_hypothesis_id: str | None
    information_need: tuple[str, ...]
    tools_to_call: tuple[ToolRequest, ...]
    hypothesis_update: HypothesisUpdate
    edit_strategy: EditStrategy
    generation_budget: int
    selection_policy: SelectionPolicy
    diagnosis: str = "Rule-derived policy decision."
    new_hypothesis: str | None = None

    def __post_init__(self) -> None:
        _nonempty(self.diagnosis, "planner_output.diagnosis")
        _nonempty(self.reason, "planner_output.reason")
        if self.active_hypothesis_id is not None:
            _nonempty(self.active_hypothesis_id, "planner_output.active_hypothesis_id")
        if self.new_hypothesis is not None:
            _nonempty(self.new_hypothesis, "planner_output.new_hypothesis")
        _unique_nonempty(self.information_need, "planner_output.information_need")
        if (
            isinstance(self.generation_budget, bool)
            or not isinstance(self.generation_budget, int)
            or self.generation_budget < 0
        ):
            raise StateValidationError("planner_output.generation_budget must be >= 0")
        generation_actions = {
            PlannerAction.GENERATE,
            PlannerAction.REFINE,
            PlannerAction.DIVERSIFY,
        }
        if self.action in generation_actions and self.generation_budget < 1:
            raise StateValidationError(f"{self.action.value} requires a positive generation_budget")
        if self.action not in generation_actions and self.generation_budget != 0:
            raise StateValidationError(
                f"{self.action.value} requires generation_budget to be zero"
            )
        if self.action in generation_actions and self.active_hypothesis_id is None:
            raise StateValidationError(f"{self.action.value} requires active_hypothesis_id")
        if self.action is PlannerAction.REFINE and self.edit_strategy.source_candidate_id is None:
            raise StateValidationError("REFINE requires edit_strategy.source_candidate_id")
        if self.action is PlannerAction.STOP and self.tools_to_call:
            raise StateValidationError("STOP must not request tools")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PlannerOutput":
        raw = _as_mapping(value, "planner_output")
        _check_keys(
            raw,
            required={
                "action",
                "reason",
                "diagnosis",
                "active_hypothesis_id",
                "new_hypothesis",
                "information_need",
                "tools_to_call",
                "hypothesis_update",
                "edit_strategy",
                "generation_budget",
                "selection_policy",
            },
            path="planner_output",
        )
        return cls(
            action=_enum(PlannerAction, raw["action"], "planner_output.action"),
            reason=raw["reason"],
            diagnosis=raw["diagnosis"],
            active_hypothesis_id=raw["active_hypothesis_id"],
            new_hypothesis=raw["new_hypothesis"],
            information_need=tuple(raw["information_need"]),
            tools_to_call=tuple(ToolRequest.from_dict(item) for item in raw["tools_to_call"]),
            hypothesis_update=HypothesisUpdate.from_dict(raw["hypothesis_update"]),
            edit_strategy=EditStrategy.from_dict(raw["edit_strategy"]),
            generation_budget=raw["generation_budget"],
            selection_policy=SelectionPolicy.from_dict(raw["selection_policy"]),
        )


@dataclass(frozen=True, slots=True)
class PlannerConfig:
    diversity_threshold: float = 0.30
    max_uncertainty: float = 0.50
    minimum_supporting_evidence: int = 1
    stagnation_limit: int = 2
    conflict_ratio_threshold: float = 0.50
    generate_budget: int = 20
    refine_budget: int = 10
    diversify_budget: int = 15
    # Dynamic proposal allocation is shared by PolicyController and native tools.
    slot_budget: int = 100
    minimum_evaluated_per_type: int = 3
    max_type_share: float = 0.50
    max_generation_batch: int = 20
    parsimony_mode: bool = False
    single_edit_min_slots: int = 70
    edit_complexity_penalty: float = 0.08
    refine_min_delta: float = 0.05

    def __post_init__(self) -> None:
        _probability(self.diversity_threshold, "planner.diversity_threshold")
        _probability(self.max_uncertainty, "planner.max_uncertainty")
        _probability(self.conflict_ratio_threshold, "planner.conflict_ratio_threshold")
        for name in (
            "minimum_supporting_evidence",
            "stagnation_limit",
            "generate_budget",
            "refine_budget",
            "diversify_budget",
            "slot_budget",
            "minimum_evaluated_per_type",
            "max_generation_batch",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise StateValidationError(f"planner.{name} must be a positive integer")
        _probability(self.max_type_share, "planner.max_type_share")
        if self.max_type_share <= 0:
            raise StateValidationError("planner.max_type_share must be > 0")
        if isinstance(self.single_edit_min_slots, bool) or self.single_edit_min_slots < 0:
            raise StateValidationError("planner.single_edit_min_slots must be >= 0")
        if self.edit_complexity_penalty < 0:
            raise StateValidationError("planner.edit_complexity_penalty must be >= 0")


@dataclass(frozen=True, slots=True)
class _Assessment:
    evidence_sufficient: bool
    quantity_sufficient: bool
    diversity_sufficient: bool
    uncertainty_acceptable: bool
    progressing: bool
    conflict_ratio: float

    @property
    def enough(self) -> bool:
        return (
            self.evidence_sufficient
            and self.quantity_sufficient
            and self.diversity_sufficient
            and self.uncertainty_acceptable
        )


class Planner(ABC):
    @abstractmethod
    def plan(self, state: DesignState) -> PlannerOutput:
        """Choose the next scientific action without mutating the supplied state."""


class RuleBasedPlanner(Planner):
    """Auditable baseline policy implementing the decision order in the design document."""

    def __init__(self, config: PlannerConfig | None = None) -> None:
        self.config = config or PlannerConfig()

    def plan(self, state: DesignState) -> PlannerOutput:
        assessment = self._assess(state)
        active = self._active_hypothesis(state)
        policy = self._selection_policy(state, assessment)

        if assessment.enough:
            return self._output(
                PlannerAction.STOP,
                state,
                assessment,
                policy,
                active,
                reason=(
                    "Pair-direction-qualified count, diversity, and uncertainty all satisfy "
                    "the stopping policy."
                ),
                hypothesis_kind=(HypothesisUpdateKind.SUPPORT if active else HypothesisUpdateKind.NONE),
                requested_status=HypothesisStatus.SUPPORTED if active else None,
            )

        if state.search.budget.remaining_iterations == 0:
            return self._output(
                PlannerAction.STOP,
                state,
                assessment,
                policy,
                active,
                reason="The iteration budget is exhausted before all acceptance criteria were met.",
            )

        if state.search.budget.tool_calls_remaining == 0:
            return self._output(
                PlannerAction.STOP,
                state,
                assessment,
                policy,
                active,
                reason="The tool-call budget is exhausted before all acceptance criteria were met.",
            )

        if not assessment.evidence_sufficient:
            needs = []
            if not state.evidence.baseline_features:
                needs.append("baseline physicochemical and evaluator features")
            evidence_count = (
                len(state.evidence.sequence_annotations)
                + len(state.evidence.knowledge_evidence)
                + len(state.evidence.tool_observations)
            )
            if evidence_count < self.config.minimum_supporting_evidence:
                needs.append("mechanistic or matched-pair evidence for rational modification")
            return self._output(
                PlannerAction.ANALYZE,
                state,
                assessment,
                policy,
                active,
                reason="The current state lacks enough structured evidence for rational editing.",
                information_need=tuple(needs),
                tools=(
                    ToolRequest(
                        "analyze_sequence",
                        "Establish baseline sequence and physicochemical features.",
                        {"sequence": state.task.source_sequence},
                    ),
                    ToolRequest(
                        "knowledge_retrieval",
                        "Retrieve evidence relevant to the objective and allowed edit types.",
                        {
                            "sequence": state.task.source_sequence,
                            "objective": state.task.objective.property,
                            "allowed_edit_types": list(
                                state.task.hard_constraints.allowed_edit_types
                            ),
                        },
                    ),
                ),
                hypothesis_kind=(HypothesisUpdateKind.CREATE if active is None else HypothesisUpdateKind.NONE),
            )

        if active is None:
            action = PlannerAction.REANALYZE if state.hypotheses else PlannerAction.ANALYZE
            return self._output(
                action,
                state,
                assessment,
                policy,
                active,
                reason="Evidence exists, but no active or supported scientific hypothesis can guide editing.",
                information_need=("formulate a testable modification hypothesis",),
                hypothesis_kind=HypothesisUpdateKind.CREATE,
            )

        if assessment.conflict_ratio >= self.config.conflict_ratio_threshold:
            return self._output(
                PlannerAction.REANALYZE,
                state,
                assessment,
                policy,
                active,
                reason=(
                    "Observed target effects conflict with the active hypothesis often enough to "
                    "require scientific reinterpretation."
                ),
                information_need=(
                    "explain the mismatch between expected and observed target effects",
                    "identify a revised mechanism consistent with failed candidates",
                ),
                tools=(
                    ToolRequest(
                        "knowledge_retrieval",
                        "Seek evidence that explains the hypothesis-evaluator conflict.",
                        {"hypothesis_id": active.id},
                    ),
                ),
                hypothesis_kind=HypothesisUpdateKind.REVISE,
                requested_status=HypothesisStatus.PARTIALLY_REJECTED,
            )

        if self._qualified_candidates(state) and not assessment.uncertainty_acceptable:
            best = self._best_candidate(self._qualified_candidates(state))
            return self._output(
                PlannerAction.VERIFY,
                state,
                assessment,
                policy,
                active,
                reason="Pair-direction-qualified candidates exist, but their uncertainty is above the acceptance limit.",
                information_need=("independent confirmation of qualified candidate effects",),
                tools=(
                    ToolRequest(
                        "evaluate_candidates",
                        "Independently verify promising candidates and secondary-property risk.",
                        {"candidate_ids": [best.id] if best else []},
                    ),
                ),
            )

        statistics = state.search.candidate_statistics
        if statistics.num_qualified == 0:
            if state.search.progress.stagnation_rounds >= self.config.stagnation_limit:
                return self._output(
                    PlannerAction.REANALYZE,
                    state,
                    assessment,
                    policy,
                    active,
                    reason=(
                        "Repeated generation has produced no qualified candidates and search has "
                        "stagnated."
                    ),
                    information_need=("diagnose why current edit strategies repeatedly fail",),
                    hypothesis_kind=HypothesisUpdateKind.REVISE,
                    requested_status=HypothesisStatus.UNCERTAIN,
                )
            return self._output(
                PlannerAction.GENERATE,
                state,
                assessment,
                policy,
                active,
                reason="The hypothesis is actionable, but no evaluated candidate is qualified yet.",
                tools=(
                    ToolRequest(
                        "generate_candidates",
                        "Generate candidates from the active hypothesis and hard constraints.",
                        {"hypothesis_id": active.id},
                    ),
                ),
                generation_budget=self._generation_budget(
                    state, self.config.generate_budget
                ),
            )

        if statistics.num_qualified > 0 and not assessment.diversity_sufficient:
            return self._output(
                PlannerAction.DIVERSIFY,
                state,
                assessment,
                policy,
                active,
                reason=(
                    "Pair-direction-qualified candidates exist, but the pool lacks sufficient "
                    "mechanistic or edit diversity."
                ),
                tools=(
                    ToolRequest(
                        "generate_candidates",
                        "Explore an alternative strategy while preserving successful patterns.",
                        {"hypothesis_id": active.id, "mode": "diversify"},
                    ),
                ),
                hypothesis_kind=HypothesisUpdateKind.EXPLORE_ALTERNATIVE,
                generation_budget=self._generation_budget(
                    state, self.config.diversify_budget
                ),
            )

        if statistics.num_qualified > 0:
            best = self._best_candidate(self._qualified_candidates(state))
            return self._output(
                PlannerAction.REFINE,
                state,
                assessment,
                policy,
                active,
                reason=(
                    "At least one qualified candidate exists, but the pool does not yet satisfy "
                    "all quantity, diversity, and uncertainty criteria."
                ),
                tools=(
                    ToolRequest(
                        "generate_candidates",
                        "Locally refine the best qualified candidate.",
                        {
                            "hypothesis_id": active.id,
                            "parent_candidate_id": best.id if best else None,
                            "mode": "refine",
                        },
                    ),
                ),
                hypothesis_kind=HypothesisUpdateKind.SUPPORT,
                requested_status=HypothesisStatus.ACTIVE,
                source_candidate_id=best.id if best else None,
                generation_budget=self._generation_budget(state, self.config.refine_budget),
            )

        return self._output(
            PlannerAction.GENERATE,
            state,
            assessment,
            policy,
            active,
            reason="Additional candidates are required to make measurable progress.",
            generation_budget=self._generation_budget(state, self.config.generate_budget),
        )

    def _assess(self, state: DesignState) -> _Assessment:
        statistics = state.search.candidate_statistics
        supporting_count = (
            len(state.evidence.sequence_annotations)
            + len(state.evidence.knowledge_evidence)
            + len(state.evidence.tool_observations)
        )
        evidence_sufficient = bool(state.evidence.baseline_features) and (
            supporting_count >= self.config.minimum_supporting_evidence
        )
        evaluated = self._evaluated_candidates(state)
        uncertainty_acceptable = state.evidence.uncertainty.overall <= self.config.max_uncertainty
        if evaluated:
            uncertainty_acceptable = uncertainty_acceptable and (
                statistics.uncertainty <= self.config.max_uncertainty
            )
        active = self._active_hypothesis(state)
        associated = [candidate for candidate in evaluated if active and candidate.hypothesis_id == active.id]
        conflicts = [
            candidate
            for candidate in associated
            if candidate_pair_effect_direction(candidate)
            in ({"improve", "worsen"} if state.task.objective.direction.value == "neutral"
                else {"worsen" if state.task.objective.direction.value == "improve" else "improve"})
        ]
        conflict_ratio = len(conflicts) / len(associated) if associated else 0.0
        return _Assessment(
            evidence_sufficient=evidence_sufficient,
            quantity_sufficient=(
                statistics.num_qualified >= state.task.generation_requirement.min_candidates
            ),
            diversity_sufficient=statistics.diversity >= self.config.diversity_threshold,
            uncertainty_acceptable=uncertainty_acceptable,
            progressing=(
                state.search.iteration == 0
                or state.search.progress.stagnation_rounds < self.config.stagnation_limit
            ),
            conflict_ratio=conflict_ratio,
        )

    def _selection_policy(
        self, state: DesignState, assessment: _Assessment
    ) -> SelectionPolicy:
        return SelectionPolicy(
            min_qualified_candidates=state.task.generation_requirement.min_candidates,
            diversity_threshold=self.config.diversity_threshold,
            max_uncertainty=self.config.max_uncertainty,
            require_constraint_pass=True,
            criteria={
                "evidence_sufficient": assessment.evidence_sufficient,
                "quantity_sufficient": assessment.quantity_sufficient,
                "diversity_sufficient": assessment.diversity_sufficient,
                "uncertainty_acceptable": assessment.uncertainty_acceptable,
                "progressing": assessment.progressing,
            },
        )

    @staticmethod
    def _active_hypothesis(state: DesignState) -> Hypothesis | None:
        for status in (HypothesisStatus.ACTIVE, HypothesisStatus.SUPPORTED):
            for hypothesis in state.hypotheses:
                if hypothesis.status is status:
                    return hypothesis
        return None

    @staticmethod
    def _evaluated_candidates(state: DesignState) -> list[Candidate]:
        return [
            candidate
            for candidate in state.candidates.candidates
            if candidate.external_evaluation is not None and candidate.objective_delta is not None
        ]

    @staticmethod
    def _qualified_candidates(state: DesignState) -> list[Candidate]:
        return [
            candidate
            for candidate in state.candidates.candidates
            if candidate.external_evaluation is not None
            and candidate.external_evaluation.qualified
            and candidate.constraint_check.passed
        ]

    @staticmethod
    def _best_candidate(candidates: list[Candidate]) -> Candidate | None:
        return max(
            candidates,
            key=lambda candidate: (
                candidate.objective_delta
                if candidate.objective_delta is not None
                else float("-inf")
            ),
            default=None,
        )

    @staticmethod
    def _generation_budget(state: DesignState, cap: int) -> int:
        deficit = max(
            1,
            state.task.generation_requirement.desired_candidates
            - state.search.candidate_statistics.num_qualified,
        )
        return min(cap, deficit)

    def _edit_strategy(
        self,
        state: DesignState,
        active: Hypothesis | None,
        *,
        source_candidate_id: str | None,
    ) -> EditStrategy:
        suggested = active.suggested_edit_strategy if active else None
        return EditStrategy(
            source_candidate_id=source_candidate_id,
            regions=suggested.regions if suggested else (),
            edit_types=(
                suggested.edit_types
                if suggested and suggested.edit_types
                else state.task.hard_constraints.allowed_edit_types
            ),
            property_direction=(
                suggested.property_direction
                if suggested
                else {state.task.objective.property: state.task.objective.direction.value}
            ),
            preserve_patterns=tuple(item.pattern for item in state.memory.successful_patterns),
            avoid_patterns=tuple(item.pattern for item in state.memory.failed_patterns),
        )

    def _output(
        self,
        action: PlannerAction,
        state: DesignState,
        assessment: _Assessment,
        policy: SelectionPolicy,
        active: Hypothesis | None,
        *,
        reason: str,
        information_need: tuple[str, ...] = (),
        tools: tuple[ToolRequest, ...] = (),
        hypothesis_kind: HypothesisUpdateKind = HypothesisUpdateKind.NONE,
        requested_status: HypothesisStatus | None = None,
        source_candidate_id: str | None = None,
        generation_budget: int = 0,
    ) -> PlannerOutput:
        del assessment
        hypothesis_id = active.id if active else None
        update_id = (
            hypothesis_id
            if hypothesis_kind
            in {
                HypothesisUpdateKind.SUPPORT,
                HypothesisUpdateKind.PARTIALLY_REJECT,
                HypothesisUpdateKind.REVISE,
                HypothesisUpdateKind.REJECT,
            }
            else None
        )
        update_reason = {
            HypothesisUpdateKind.NONE: "No hypothesis status change is requested by this decision.",
            HypothesisUpdateKind.CREATE: "Create a testable hypothesis from the newly acquired evidence.",
            HypothesisUpdateKind.SUPPORT: "Retain the useful hypothesis while collecting further evidence.",
            HypothesisUpdateKind.PARTIALLY_REJECT: "Observed trade-offs invalidate part of the hypothesis.",
            HypothesisUpdateKind.REVISE: "Revise the hypothesis to explain conflicting observations.",
            HypothesisUpdateKind.REJECT: "Reject the hypothesis because observations contradict it.",
            HypothesisUpdateKind.EXPLORE_ALTERNATIVE: "Create an alternative mechanism to increase diversity.",
        }[hypothesis_kind]
        return PlannerOutput(
            action=action,
            reason=reason,
            active_hypothesis_id=hypothesis_id,
            information_need=information_need,
            # The baseline uses the same executable dependency plan as the LLM path.
            tools_to_call=required_tool_requests(action),
            hypothesis_update=HypothesisUpdate(
                kind=hypothesis_kind,
                hypothesis_id=update_id,
                rationale=update_reason,
                requested_status=requested_status,
            ),
            edit_strategy=self._edit_strategy(
                state, active, source_candidate_id=source_candidate_id
            ),
            generation_budget=generation_budget,
            selection_policy=policy,
        )
