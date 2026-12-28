"""Hard policy controller for the two-layer single-agent planner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from single_agent.planner import (
    PlannerAction,
    PlannerConfig,
    SelectionPolicy,
    candidate_pair_effect_direction,
)
from single_agent.dynamic_budget import (
    DynamicBudgetAllocation,
    DynamicBudgetAllocator,
    DynamicBudgetConfig,
)
from single_agent.modification_space import ModificationSpaceError, expand_modification_terms
from single_agent.state import Candidate, DesignState, Hypothesis, HypothesisStatus, Serializable


DEFAULT_ALLOWED_TOOLS = (
    "analyze_sequence",
    "knowledge_retrieval",
    "generate_candidates",
    "check_constraints",
    "evaluate_candidates",
)


@dataclass(frozen=True, slots=True)
class PlannerPolicy(Serializable):
    """Non-negotiable action bounds derived deterministically from a DesignState."""

    allowed_actions: tuple[PlannerAction, ...]
    terminal_reason: str | None
    eligible_hypothesis_ids: tuple[str, ...]
    refinable_candidate_ids: tuple[str, ...]
    allowed_tool_names: tuple[str, ...]
    generation_budget_limits: Mapping[str, int]
    selection_policy: SelectionPolicy
    dynamic_budget_allocation: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.allowed_actions:
            raise ValueError("planner policy must expose at least one allowed action")
        if len(self.allowed_actions) != len(set(self.allowed_actions)):
            raise ValueError("planner policy allowed_actions must be unique")
        if self.terminal_reason is not None and self.allowed_actions != (PlannerAction.STOP,):
            raise ValueError("terminal policy must allow only STOP")
        for values, name in (
            (self.eligible_hypothesis_ids, "eligible_hypothesis_ids"),
            (self.refinable_candidate_ids, "refinable_candidate_ids"),
            (self.allowed_tool_names, "allowed_tool_names"),
        ):
            if not all(isinstance(item, str) and item for item in values):
                raise ValueError(f"planner policy {name} must contain non-empty strings")
            if len(values) != len(set(values)):
                raise ValueError(f"planner policy {name} must not contain duplicates")
        limits = dict(self.generation_budget_limits)
        expected = {action.value for action in (PlannerAction.GENERATE, PlannerAction.REFINE, PlannerAction.DIVERSIFY)}
        if set(limits) != expected:
            raise ValueError(f"planner policy generation budget keys must be {sorted(expected)}")
        if not all(isinstance(value, int) and not isinstance(value, bool) and value >= 1 for value in limits.values()):
            raise ValueError("planner policy generation budget limits must be positive integers")
        object.__setattr__(self, "generation_budget_limits", limits)
        object.__setattr__(self, "dynamic_budget_allocation", dict(self.dynamic_budget_allocation))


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


class PolicyController:
    """Determine feasible planner actions without choosing a scientific strategy."""

    def __init__(
        self,
        config: PlannerConfig | None = None,
        *,
        allowed_tool_names: tuple[str, ...] = DEFAULT_ALLOWED_TOOLS,
    ) -> None:
        self.config = config or PlannerConfig()
        self.allocator = DynamicBudgetAllocator(
            DynamicBudgetConfig(
                slot_budget=self.config.slot_budget,
                minimum_evaluated_per_type=self.config.minimum_evaluated_per_type,
                max_type_share=self.config.max_type_share,
                max_batch_size=self.config.max_generation_batch,
                parsimony_mode=self.config.parsimony_mode,
                single_edit_min_slots=self.config.single_edit_min_slots,
                edit_complexity_penalty=self.config.edit_complexity_penalty,
            )
        )
        if not allowed_tool_names:
            raise ValueError("allowed_tool_names must not be empty")
        self.allowed_tool_names = tuple(allowed_tool_names)

    def evaluate(self, state: DesignState) -> PlannerPolicy:
        assessment = self._assess(state)
        eligible_hypotheses = tuple(item.id for item in self._eligible_hypotheses(state))
        qualified_candidates = self._qualified_candidates(state)
        automatic_generation_available = self._automatic_generation_available(state)
        allocation = self.allocator.allocate(
            state,
            requested_slots=max(1, self.config.max_generation_batch),
            action=PlannerAction.GENERATE.value,
        )
        raw_refinable = [
            item
            for item in qualified_candidates
            if len(item.operations) < state.task.hard_constraints.max_edits
        ]
        if self.config.parsimony_mode:
            single_edit_gate_open = (
                allocation.consumed_slots >= self.config.single_edit_min_slots
                or "legal_space_exhausted" in allocation.exceptions
            )
            if not single_edit_gate_open:
                refinable_pool = []
            else:
                high_gain = [
                    item
                    for item in raw_refinable
                    if float(item.objective_delta or 0.0) >= self.config.refine_min_delta
                ]
                refinable_pool = sorted(
                    high_gain or raw_refinable,
                    key=lambda item: (-float(item.objective_delta or 0.0), item.id),
                )
        else:
            refinable_pool = raw_refinable
        refinable_candidates = tuple(item.id for item in refinable_pool)
        refinement_allocation = self.allocator.allocate(
            state,
            requested_slots=max(1, self.config.max_generation_batch),
            action=PlannerAction.REFINE.value,
            source_candidate=refinable_pool[0] if refinable_pool else None,
        )
        self._current_allocation = allocation
        limits = {
            PlannerAction.GENERATE.value: min(
                self._generation_budget(state, self.config.generate_budget),
                max(1, self.allocator.action_limit(
                    allocation, PlannerAction.GENERATE.value, self.config.generate_budget
                )),
            ),
            PlannerAction.REFINE.value: min(
                self._generation_budget(state, self.config.refine_budget),
                max(1, self.allocator.action_limit(
                    refinement_allocation, PlannerAction.REFINE.value, self.config.refine_budget
                )),
            ),
            PlannerAction.DIVERSIFY.value: min(
                self._generation_budget(state, self.config.diversify_budget),
                max(1, self.allocator.action_limit(
                    allocation, PlannerAction.DIVERSIFY.value, self.config.diversify_budget
                )),
            ),
        }
        selection = self._selection_policy(state, assessment)
        if allocation.remaining_slots == 0:
            return self._policy(
                (PlannerAction.STOP,),
                "The dynamic proposal-slot budget is exhausted.",
                eligible_hypotheses,
                refinable_candidates,
                {name: max(1, value) for name, value in limits.items()},
                selection,
            )

        if assessment.enough:
            return self._policy(
                (PlannerAction.STOP,),
                "All stopping criteria are satisfied.",
                eligible_hypotheses,
                refinable_candidates,
                limits,
                selection,
            )
        if state.search.budget.remaining_iterations == 0:
            return self._policy(
                (PlannerAction.STOP,),
                "The iteration budget is exhausted.",
                eligible_hypotheses,
                refinable_candidates,
                limits,
                selection,
            )
        if state.search.budget.tool_calls_remaining == 0:
            return self._policy(
                (PlannerAction.STOP,),
                "The tool-call budget is exhausted.",
                eligible_hypotheses,
                refinable_candidates,
                limits,
                selection,
            )
        if not assessment.evidence_sufficient:
            return self._policy(
                (PlannerAction.ANALYZE,),
                None,
                eligible_hypotheses,
                refinable_candidates,
                limits,
                selection,
            )
        if not eligible_hypotheses:
            return self._policy(
                (PlannerAction.ANALYZE, PlannerAction.REANALYZE),
                None,
                (),
                refinable_candidates,
                limits,
                selection,
            )

        actions: list[PlannerAction] = []
        statistics = state.search.candidate_statistics
        evaluated = self._evaluated_candidates(state)
        unevaluated = [
            candidate
            for candidate in state.candidates.candidates
            if candidate.constraint_check.passed and candidate.external_evaluation is None
        ]
        if unevaluated:
            actions.append(PlannerAction.VERIFY)
        if (
            automatic_generation_available
            and statistics.num_qualified < state.task.generation_requirement.min_candidates
        ):
            actions.append(PlannerAction.GENERATE)
        if automatic_generation_available and refinable_candidates:
            actions.append(PlannerAction.REFINE)
        if automatic_generation_available and not assessment.diversity_sufficient:
            actions.append(PlannerAction.DIVERSIFY)
        if evaluated and not assessment.uncertainty_acceptable:
            actions.append(PlannerAction.VERIFY)
        if (
            assessment.conflict_ratio >= self.config.conflict_ratio_threshold
            or state.search.progress.stagnation_rounds >= self.config.stagnation_limit
        ):
            actions.append(PlannerAction.REANALYZE)
        if not actions:
            if automatic_generation_available:
                actions.append(PlannerAction.GENERATE)
            else:
                return self._policy(
                    (PlannerAction.STOP,),
                    "No executable generated operation is allowed; add an event-backed candidate with "
                    "isomeric_smiles and modification_events for screening.",
                    eligible_hypotheses,
                    refinable_candidates,
                    limits,
                    selection,
                )
        return self._policy(
            tuple(dict.fromkeys(actions)),
            None,
            eligible_hypotheses,
            refinable_candidates,
            limits,
            selection,
        )

    def _policy(
        self,
        actions: tuple[PlannerAction, ...],
        terminal_reason: str | None,
        hypotheses: tuple[str, ...],
        candidates: tuple[str, ...],
        limits: Mapping[str, int],
        selection: SelectionPolicy,
        allocation: DynamicBudgetAllocation | None = None,
    ) -> PlannerPolicy:
        if allocation is None:
            allocation = self._current_allocation
        return PlannerPolicy(
            allowed_actions=actions,
            terminal_reason=terminal_reason,
            eligible_hypothesis_ids=hypotheses,
            refinable_candidate_ids=candidates,
            allowed_tool_names=self.allowed_tool_names,
            generation_budget_limits=limits,
            selection_policy=selection,
            dynamic_budget_allocation=allocation.to_dict(),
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
        eligible = self._eligible_hypotheses(state)
        active_id = eligible[0].id if eligible else None
        associated = [
            candidate
            for candidate in evaluated
            if active_id is not None and candidate.hypothesis_id == active_id
        ]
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
    def _eligible_hypotheses(state: DesignState) -> list[Hypothesis]:
        return [
            item
            for status in (HypothesisStatus.ACTIVE, HypothesisStatus.SUPPORTED)
            for item in state.hypotheses
            if item.status is status
        ]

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
            and bool(candidate.operations)
        ]

    @staticmethod
    def _automatic_generation_available(state: DesignState) -> bool:
        parent_context = state.task.parent_chemical_context
        if parent_context is not None and not parent_context.automatically_extendable:
            return False
        try:
            return bool(expand_modification_terms(state.task.hard_constraints.allowed_edit_types))
        except ModificationSpaceError:
            return False

    @staticmethod
    def _generation_budget(state: DesignState, cap: int) -> int:
        deficit = max(
            1,
            state.task.generation_requirement.desired_candidates
            - state.search.candidate_statistics.num_qualified,
        )
        return min(cap, deficit)
