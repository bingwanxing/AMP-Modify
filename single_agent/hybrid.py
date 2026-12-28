"""Two-layer Planner: deterministic policy bounds plus LLM scientific reasoning."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from single_agent.planner import (
    EditStrategy,
    HypothesisUpdate,
    HypothesisUpdateKind,
    Planner,
    PlannerAction,
    PlannerConfig,
    PlannerOutput,
    required_tool_names,
)
from single_agent.modification_space import (
    ModificationSpaceError,
    compile_generation_constraints,
    expand_modification_terms,
    validate_regions,
)
from single_agent.policy import PlannerPolicy, PolicyController
from single_agent.dynamic_budget import DynamicBudgetAllocator, DynamicBudgetConfig
from single_agent.reasoner import LLMReasoner, PlannerReasoningError, ReasonerDecision
from single_agent.state import DesignState, HypothesisStatus


class PlannerPolicyError(PlannerReasoningError):
    """The reasoner response violates a hard policy boundary."""


class ActionFormatter:
    """Turn a reasoner response into the fixed public output after policy enforcement."""

    _GENERATION_ACTIONS = {
        PlannerAction.GENERATE,
        PlannerAction.REFINE,
        PlannerAction.DIVERSIFY,
    }

    def format(
        self,
        decision: ReasonerDecision,
        state: DesignState,
        policy: PlannerPolicy,
    ) -> PlannerOutput:
        if decision.action not in policy.allowed_actions:
            raise PlannerPolicyError(
                f"action {decision.action.value} is not allowed; allowed actions are "
                f"{[item.value for item in policy.allowed_actions]}"
            )
        if decision.active_hypothesis_id is not None and (
            decision.active_hypothesis_id not in policy.eligible_hypothesis_ids
        ):
            raise PlannerPolicyError("active_hypothesis_id is not eligible in the current policy")
        if decision.action in self._GENERATION_ACTIONS:
            # Coverage is a code-owned gate.  The LLM still supplies regions,
            # exclusions, and rationale, but cannot concentrate an early batch
            # on one mechanism when several hard-allowed types are available.
            allocation_payload = policy.dynamic_budget_allocation
            allocator = DynamicBudgetAllocator(
                DynamicBudgetConfig(
                    slot_budget=int(allocation_payload.get("slot_budget", 100)),
                    max_type_share=float(allocation_payload.get("max_type_slots", 50))
                    / max(1, int(allocation_payload.get("slot_budget", 100))),
                    max_batch_size=max(
                        1,
                        int(allocation_payload.get("requested_slots", 20)),
                    ),
                    parsimony_mode=bool(allocation_payload.get("parsimony_mode", False)),
                    single_edit_min_slots=int(allocation_payload.get("single_edit_min_slots", 70)),
                    edit_complexity_penalty=float(allocation_payload.get("edit_complexity_penalty", 0.08)),
                )
            )
            try:
                allocation = allocator.allocate(
                    state,
                    requested_slots=max(1, decision.generation_budget),
                    action=decision.action.value,
                    strategy=decision.edit_strategy,
                    source_candidate=decision.edit_strategy.source_candidate_id,
                )
            except ModificationSpaceError as exc:
                raise PlannerPolicyError(
                    f"edit strategy cannot produce an executable candidate space: {exc}"
                ) from exc
            try:
                strategy_types = expand_modification_terms(decision.edit_strategy.edit_types)
            except ModificationSpaceError:
                strategy_types = ()
            if (
                allocation.phase == "coverage"
                and len(allocation.available_types) > 1
                and "user_type_constraint" not in allocation.exceptions
                and strategy_types
            ):
                decision = replace(
                    decision,
                    edit_strategy=replace(
                        decision.edit_strategy,
                        edit_types=(
                            decision.edit_strategy.edit_types
                            if decision.edit_strategy.edit_types
                            == ("ALL_EXECUTABLE_MODIFICATIONS",)
                            else state.task.hard_constraints.allowed_edit_types
                        ),
                    ),
                )
            if decision.active_hypothesis_id is None:
                raise PlannerPolicyError(
                    f"{decision.action.value} requires an eligible active_hypothesis_id"
                )
            limit = policy.generation_budget_limits[decision.action.value]
            if not 1 <= decision.generation_budget <= limit:
                raise PlannerPolicyError(
                    f"generation_budget for {decision.action.value} must be between 1 and {limit}"
                )
        elif decision.generation_budget != 0:
            raise PlannerPolicyError(
                f"generation_budget must be 0 for {decision.action.value}"
            )
        if decision.action is PlannerAction.REFINE:
            source = decision.edit_strategy.source_candidate_id
            if source not in policy.refinable_candidate_ids:
                candidate = next(
                    (item for item in state.candidates.candidates if item.id == source),
                    None,
                )
                if source is None:
                    reason = "no source_candidate_id was provided"
                elif candidate is None:
                    reason = "the candidate does not exist in the current state"
                elif candidate.external_evaluation is None and any(
                    item.external_evaluation is not None for item in state.candidates.candidates
                ):
                    reason = "the candidate has not been externally evaluated"
                elif candidate.external_evaluation is not None and not candidate.external_evaluation.qualified:
                    reason = "external evaluation marks the candidate as unqualified"
                elif not candidate.constraint_check.passed:
                    reason = (
                        "the candidate failed hard-constraint validation"
                        + (
                            f": {list(candidate.constraint_check.violations)}"
                            if candidate.constraint_check.violations
                            else ""
                        )
                    )
                elif not candidate.operations:
                    reason = "the candidate has no executable modification operations"
                elif len(candidate.operations) >= state.task.hard_constraints.max_edits:
                    limit = state.task.hard_constraints.max_edits
                    reason = (
                        f"the candidate already uses {len(candidate.operations)}/{limit} "
                        "allowed modification operations (max_edits reached)"
                    )
                else:
                    reason = "the candidate is not in the current policy's refinable candidate list"
                raise PlannerPolicyError(
                    f"REFINE source_candidate_id={source!r} is not refinable: {reason}. "
                    "Choose an ID from policy.refinable_candidate_ids or select another "
                    "allowed action."
                )
        if decision.action is PlannerAction.STOP and policy.terminal_reason is None:
            raise PlannerPolicyError("STOP is only allowed for a terminal policy state")
        unknown_tools = sorted(
            {item.name for item in decision.tools_to_call} - set(policy.allowed_tool_names)
        )
        if unknown_tools:
            raise PlannerPolicyError(f"unknown or disallowed tools: {unknown_tools}")
        try:
            allowed_edit_types = set(
                expand_modification_terms(state.task.hard_constraints.allowed_edit_types)
            )
            requested_edit_types = (
                set(expand_modification_terms(decision.edit_strategy.edit_types))
                if decision.edit_strategy.edit_types
                else allowed_edit_types
            )
            included_regions = validate_regions(
                decision.edit_strategy.regions, field="edit_strategy.regions"
            )
            excluded_regions = validate_regions(
                decision.edit_strategy.exclude_regions,
                field="edit_strategy.exclude_regions",
            )
        except ValueError as exc:
            raise PlannerPolicyError(str(exc)) from exc
        region_overlap = sorted(set(included_regions) & set(excluded_regions))
        if region_overlap:
            raise PlannerPolicyError(
                f"generation regions cannot both include and exclude {region_overlap}"
            )
        invalid_edit_types = sorted(requested_edit_types - allowed_edit_types)
        if invalid_edit_types:
            raise PlannerPolicyError(f"edit strategy uses disallowed edit types: {invalid_edit_types}")
        invalid_positions = sorted(
            position
            for position in decision.edit_strategy.protected_positions
            if position > len(state.task.source_sequence)
        )
        if invalid_positions:
            raise PlannerPolicyError(
                f"edit strategy protects positions outside the source sequence: {invalid_positions}"
            )
        if decision.action in self._GENERATION_ACTIONS:
            try:
                compile_generation_constraints(state, decision.edit_strategy)
            except ModificationSpaceError as exc:
                raise PlannerPolicyError(
                    f"edit strategy cannot produce an executable candidate space: {exc}"
                ) from exc
        expected_tools = required_tool_names(decision.action)
        requested_tools = tuple(item.name for item in decision.tools_to_call)
        if requested_tools != expected_tools:
            raise PlannerPolicyError(
                f"{decision.action.value} requires tools in dependency order {list(expected_tools)}, "
                f"got {list(requested_tools)}"
            )
        if decision.new_hypothesis is not None and decision.hypothesis_update.kind not in {
            HypothesisUpdateKind.CREATE,
            HypothesisUpdateKind.REVISE,
            HypothesisUpdateKind.EXPLORE_ALTERNATIVE,
        }:
            raise PlannerPolicyError(
                "new_hypothesis requires CREATE, REVISE, or EXPLORE_ALTERNATIVE update"
            )
        return PlannerOutput(
            action=decision.action,
            diagnosis=decision.diagnosis,
            reason=decision.reason,
            active_hypothesis_id=decision.active_hypothesis_id,
            new_hypothesis=decision.new_hypothesis,
            information_need=decision.information_need,
            tools_to_call=decision.tools_to_call,
            hypothesis_update=decision.hypothesis_update,
            edit_strategy=decision.edit_strategy,
            generation_budget=decision.generation_budget,
            selection_policy=policy.selection_policy,
        )

    @staticmethod
    def terminal_output(state: DesignState, policy: PlannerPolicy) -> PlannerOutput:
        if policy.terminal_reason is None:
            raise PlannerPolicyError("non-terminal policy cannot produce a forced terminal output")
        return PlannerOutput(
            action=PlannerAction.STOP,
            diagnosis=policy.terminal_reason,
            reason=policy.terminal_reason,
            active_hypothesis_id=(
                policy.eligible_hypothesis_ids[0] if policy.eligible_hypothesis_ids else None
            ),
            new_hypothesis=None,
            information_need=(),
            tools_to_call=(),
            hypothesis_update=HypothesisUpdate(
                kind=HypothesisUpdateKind.NONE,
                hypothesis_id=None,
                rationale="Terminal policy condition prevents another scientific action.",
                requested_status=None,
            ),
            edit_strategy=EditStrategy(
                edit_types=state.task.hard_constraints.allowed_edit_types,
                property_direction={
                    state.task.objective.property: state.task.objective.direction.value
                },
            ),
            generation_budget=0,
            selection_policy=policy.selection_policy,
        )


@dataclass(slots=True)
class HybridPlanner(Planner):
    """Use rules for feasibility and an LLM for all non-terminal scientific choices."""

    policy_controller: PolicyController
    reasoner: LLMReasoner
    formatter: ActionFormatter

    def __init__(
        self,
        reasoner: LLMReasoner,
        *,
        policy_controller: PolicyController | None = None,
        formatter: ActionFormatter | None = None,
    ) -> None:
        self.policy_controller = policy_controller or PolicyController()
        self.reasoner = reasoner
        self.formatter = formatter or ActionFormatter()

    @classmethod
    def from_env(cls, *, policy_config: PlannerConfig | None = None) -> "HybridPlanner":
        return cls(
            LLMReasoner.from_env(),
            policy_controller=PolicyController(policy_config),
        )

    def policy(self, state: DesignState) -> PlannerPolicy:
        return self.policy_controller.evaluate(state)

    def plan(self, state: DesignState) -> PlannerOutput:
        policy = self.policy(state)
        if policy.terminal_reason is not None:
            return self.formatter.terminal_output(state, policy)

        errors: list[str] = []
        for _ in range(self.reasoner.config.max_attempts):
            try:
                decision = self.reasoner.request(
                    state,
                    policy,
                    correction_errors=tuple(errors),
                )
                return self.formatter.format(decision, state, policy)
            except (PlannerPolicyError, PlannerReasoningError) as exc:
                errors.append(str(exc))
        raise PlannerReasoningError(
            "LLM planner produced no valid policy-compliant decision after "
            f"{self.reasoner.config.max_attempts} attempt(s): {errors[-1]}"
        )
