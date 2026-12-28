"""Stateful execution loop for the standalone single-agent AMP system."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from generation.validator import canonical_json
from single_agent.planner import (
    EditStrategy,
    HypothesisUpdateKind,
    Planner,
    PlannerAction,
    PlannerOutput,
    required_tool_names,
)
from single_agent.state import (
    Candidate,
    CandidateStatus,
    ConstraintCheck,
    DesignState,
    EvidenceRelation,
    EvidenceState,
    ExpectedEffect,
    ExternalEvaluation,
    Hypothesis,
    HypothesisStatus,
    KnowledgeEvidence,
    SequenceAnnotation,
    SuggestedEditStrategy,
    ToolObservation,
)
from single_agent.tools import (
    AmpToolRegistry,
    ToolContext,
    ToolExecutionError,
    ToolResult,
    build_amp_tool_registry,
)


class AgentExecutorError(RuntimeError):
    """Raised when a planned action cannot be reduced into a valid State."""


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    state: DesignState
    decision: PlannerOutput
    tool_results: tuple[ToolResult, ...]
    terminal: bool


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    state: DesignState
    steps: tuple[ExecutionResult, ...]
    terminal: bool
    candidate_target_reached: bool = False


def candidate_diversity(candidates: Sequence[Candidate]) -> float:
    """Return the mean operation-set Jaccard distance for valid candidates."""
    valid = [item for item in candidates if item.constraint_check.passed]
    if len(valid) < 2:
        return 0.0
    signatures = [
        (
            frozenset(canonical_json(dict(operation)) for operation in candidate.operations)
            if candidate.operations
            else frozenset({canonical_json(dict(candidate.event_backed_input or {}))})
        )
        for candidate in valid
    ]
    distances: list[float] = []
    for index, left in enumerate(signatures):
        for right in signatures[index + 1 :]:
            union = left | right
            distances.append(1.0 - len(left & right) / len(union) if union else 0.0)
    return sum(distances) / len(distances) if distances else 0.0


class AgentExecutor:
    """Execute Planner actions using only native ``single_agent.tools``.

    The executor owns state transitions, budget accounting, audit records and
    checkpointing. Tools are deterministic computations over ``ToolContext`` and
    return JSON-compatible payloads; no legacy project package is imported here.
    """

    def __init__(self, *, tool_registry: AmpToolRegistry | None = None) -> None:
        self.tool_registry = tool_registry or build_amp_tool_registry()

    def execute(
        self,
        state: DesignState,
        decision: PlannerOutput,
        *,
        checkpoint_path: str | Path | None = None,
    ) -> ExecutionResult:
        """Execute exactly one decision and return a new, fully validated State."""
        if decision.action is PlannerAction.STOP:
            updated = self._apply_hypothesis_update(state, decision)
            updated = updated.record_decision(self._decision_record(state, decision, ()))
            self._checkpoint(checkpoint_path, updated)
            return ExecutionResult(updated, decision, (), True)

        workflow = self._workflow(decision)
        required_calls = len(workflow)
        if required_calls > state.search.budget.tool_calls_remaining:
            raise AgentExecutorError(
                f"{decision.action.value} requires {required_calls} tool calls, but only "
                f"{state.search.budget.tool_calls_remaining} remain"
            )

        try:
            if decision.action in {PlannerAction.ANALYZE, PlannerAction.REANALYZE}:
                updated, results = self._run_analysis(state, decision, workflow)
            elif decision.action in {
                PlannerAction.GENERATE,
                PlannerAction.REFINE,
                PlannerAction.DIVERSIFY,
            }:
                updated, results = self._run_generation(state, decision, workflow)
            elif decision.action is PlannerAction.VERIFY:
                updated, results = self._run_verification(state, decision, workflow)
            else:
                raise AgentExecutorError(f"unsupported planner action: {decision.action.value}")
        except ToolExecutionError as exc:
            raise AgentExecutorError(str(exc)) from exc

        updated = self._append_tool_observations(updated, results)
        updated = self._consume_tool_calls(updated, len(results))
        improvement = max(
            0.0,
            updated.search.candidate_statistics.best_objective_delta
            - state.search.candidate_statistics.best_objective_delta,
        )
        updated = updated.advance_iteration(improvement)
        updated = updated.record_decision(self._decision_record(state, decision, results))
        self._checkpoint(checkpoint_path, updated)
        return ExecutionResult(updated, decision, tuple(results), False)

    def run(
        self,
        state: DesignState,
        planner: Planner,
        *,
        max_steps: int | None = None,
        candidate_target: int | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> AgentRunResult:
        """Repeatedly plan and execute until a target, terminal policy, or step limit."""
        if max_steps is not None and (
            isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1
        ):
            raise ValueError("max_steps must be a positive integer or null")
        if candidate_target is not None and (
            isinstance(candidate_target, bool)
            or not isinstance(candidate_target, int)
            or candidate_target < 1
        ):
            raise ValueError("candidate_target must be a positive integer or null")
        limit = max_steps if max_steps is not None else state.search.budget.remaining_iterations + 1
        current = state
        steps: list[ExecutionResult] = []
        for _ in range(limit):
            if (
                candidate_target is not None
                and current.search.candidate_statistics.num_generated >= candidate_target
            ):
                return AgentRunResult(current, tuple(steps), True, True)
            decision = planner.plan(current)
            if (
                candidate_target is not None
                and decision.action
                in {PlannerAction.GENERATE, PlannerAction.REFINE, PlannerAction.DIVERSIFY}
            ):
                remaining = (
                    candidate_target
                    - current.search.candidate_statistics.num_generated
                )
                decision = replace(
                    decision,
                    generation_budget=min(decision.generation_budget, remaining),
                )
            result = self.execute(
                current,
                decision,
                checkpoint_path=checkpoint_path,
            )
            steps.append(result)
            current = result.state
            if (
                candidate_target is not None
                and current.search.candidate_statistics.num_generated >= candidate_target
            ):
                return AgentRunResult(current, tuple(steps), True, True)
            if result.terminal:
                return AgentRunResult(current, tuple(steps), True)
        return AgentRunResult(current, tuple(steps), False)

    def _run_analysis(
        self, state: DesignState, decision: PlannerOutput, workflow: tuple[str, ...]
    ) -> tuple[DesignState, list[ToolResult]]:
        analysis = self._execute_tool(workflow[0], state, decision, None)
        knowledge = self._execute_tool(workflow[1], state, decision, None)
        descriptors = analysis.payload.get("descriptors")
        annotations = analysis.payload.get("annotations")
        evidence = knowledge.payload.get("evidence")
        if not isinstance(descriptors, Mapping) or not isinstance(annotations, list) or not isinstance(evidence, list):
            raise AgentExecutorError("native analysis tools returned an incomplete payload")
        updated_evidence = replace(
            state.evidence,
            baseline_features=dict(descriptors),
            sequence_annotations=self._merge_annotations(state.evidence, annotations),
            knowledge_evidence=self._merge_knowledge(state.evidence, evidence),
        )
        updated = self._apply_hypothesis_update(state.with_evidence(updated_evidence), decision)
        return updated, [analysis, knowledge]

    def _run_generation(
        self, state: DesignState, decision: PlannerOutput, workflow: tuple[str, ...]
    ) -> tuple[DesignState, list[ToolResult]]:
        # CREATE / EXPLORE_ALTERNATIVE must establish a candidate owner first.
        working = self._apply_hypothesis_update(state, decision)
        active_id = self._active_hypothesis_id(working, decision)
        generated_result = self._execute_tool(workflow[0], working, decision, active_id)
        raw_candidates = generated_result.payload.get("candidates")
        if not isinstance(raw_candidates, list):
            raise AgentExecutorError("generate_candidates result is missing candidates")
        generated = tuple(Candidate.from_dict(item) for item in raw_candidates)
        constraints = self._execute_tool(
            workflow[1], working, decision, active_id, candidates=generated
        )
        checked = self._apply_constraint_checks(generated, constraints)
        merged = self._merge_candidates(working.candidates.candidates, checked)
        working = working.with_candidates(
            merged,
            diversity=candidate_diversity(merged),
            uncertainty=working.search.candidate_statistics.uncertainty,
        )
        valid_new = tuple(item for item in checked if item.constraint_check.passed)
        results = [generated_result, constraints]
        if valid_new:
            evaluation = self._execute_tool(
                workflow[2], working, decision, active_id, candidates=valid_new
            )
            working = self._apply_evaluations(working, evaluation)
            results.append(evaluation)
        return working, results

    def _run_verification(
        self, state: DesignState, decision: PlannerOutput, workflow: tuple[str, ...]
    ) -> tuple[DesignState, list[ToolResult]]:
        candidates = tuple(
            item for item in state.candidates.candidates if item.constraint_check.passed
        )
        if not candidates:
            raise AgentExecutorError("VERIFY requires at least one constraint-valid candidate")
        active_id = self._active_hypothesis_id(state, decision)
        evaluation = self._execute_tool(
            workflow[0], state, decision, active_id, candidates=candidates
        )
        updated = self._apply_hypothesis_update(self._apply_evaluations(state, evaluation), decision)
        return updated, [evaluation]

    def _execute_tool(
        self,
        name: str,
        state: DesignState,
        decision: PlannerOutput,
        active_hypothesis_id: str | None,
        *,
        candidates: Sequence[Candidate] = (),
    ) -> ToolResult:
        return self.tool_registry.execute(
            name,
            ToolContext(
                state=state,
                decision=decision,
                active_hypothesis_id=active_hypothesis_id,
                candidates=tuple(candidates),
            ),
        )

    @staticmethod
    def _workflow(decision: PlannerOutput) -> tuple[str, ...]:
        expected = required_tool_names(decision.action)
        requested = tuple(item.name for item in decision.tools_to_call)
        if requested != expected:
            raise AgentExecutorError(
                f"{decision.action.value} must execute the dependency-ordered tool plan "
                f"{list(expected)}, got {list(requested)}"
            )
        return requested

    def _apply_hypothesis_update(self, state: DesignState, decision: PlannerOutput) -> DesignState:
        update = decision.hypothesis_update
        if update.kind is HypothesisUpdateKind.NONE:
            return state
        hypotheses = list(state.hypotheses)
        indices = {item.id: index for index, item in enumerate(hypotheses)}
        if update.kind in {HypothesisUpdateKind.CREATE, HypothesisUpdateKind.EXPLORE_ALTERNATIVE}:
            identifier = self._next_hypothesis_id(indices)
            support = tuple(
                item.id
                for item in state.evidence.knowledge_evidence
                if item.support is EvidenceRelation.SUPPORT
            )
            hypotheses.append(
                Hypothesis(
                    id=identifier,
                    statement=decision.new_hypothesis or decision.reason,
                    expected_effect=ExpectedEffect(
                        target_property=0.0,
                        secondary_properties={
                            item.property: 0.0 for item in state.task.secondary_objectives
                        },
                    ),
                    confidence=0.5,
                    supporting_evidence=support,
                    conflicting_evidence=(),
                    suggested_edit_strategy=_suggested_strategy(decision.edit_strategy),
                    status=HypothesisStatus.ACTIVE,
                )
            )
            return state.with_hypotheses(hypotheses)
        if update.hypothesis_id not in indices:
            raise AgentExecutorError(f"unknown hypothesis in update: {update.hypothesis_id!r}")
        index = indices[update.hypothesis_id]
        current = hypotheses[index]
        default = {
            HypothesisUpdateKind.SUPPORT: HypothesisStatus.SUPPORTED,
            HypothesisUpdateKind.PARTIALLY_REJECT: HypothesisStatus.PARTIALLY_REJECTED,
            HypothesisUpdateKind.REVISE: HypothesisStatus.UNCERTAIN,
            HypothesisUpdateKind.REJECT: HypothesisStatus.REJECTED,
        }.get(update.kind)
        if default is None:
            raise AgentExecutorError(f"unsupported hypothesis update: {update.kind.value}")
        hypotheses[index] = replace(
            current,
            statement=(decision.new_hypothesis or current.statement)
            if update.kind is HypothesisUpdateKind.REVISE
            else current.statement,
            suggested_edit_strategy=_suggested_strategy(decision.edit_strategy),
            status=update.requested_status or default,
        )
        updated = state.with_hypotheses(hypotheses)
        if hypotheses[index].status is HypothesisStatus.REJECTED:
            updated = replace(
                updated,
                memory=replace(
                    updated.memory,
                    rejected_hypotheses=tuple(
                        dict.fromkeys((*updated.memory.rejected_hypotheses, hypotheses[index].id))
                    ),
                ),
            )
        return updated

    @staticmethod
    def _next_hypothesis_id(existing: Mapping[str, int]) -> str:
        index = 1
        while f"H{index}" in existing:
            index += 1
        return f"H{index}"

    @staticmethod
    def _active_hypothesis_id(state: DesignState, decision: PlannerOutput) -> str | None:
        if decision.hypothesis_update.kind in {
            HypothesisUpdateKind.CREATE,
            HypothesisUpdateKind.EXPLORE_ALTERNATIVE,
        }:
            return state.hypotheses[-1].id if state.hypotheses else None
        return decision.active_hypothesis_id

    @staticmethod
    def _merge_annotations(
        evidence: EvidenceState, values: Sequence[Any]
    ) -> tuple[SequenceAnnotation, ...]:
        known = {item.id for item in evidence.sequence_annotations}
        additions = [SequenceAnnotation.from_dict(item) for item in values if item["id"] not in known]
        return (*evidence.sequence_annotations, *additions)

    @staticmethod
    def _merge_knowledge(
        evidence: EvidenceState, values: Sequence[Any]
    ) -> tuple[KnowledgeEvidence, ...]:
        known = {item.id for item in evidence.knowledge_evidence}
        additions = [KnowledgeEvidence.from_dict(item) for item in values if item["id"] not in known]
        return (*evidence.knowledge_evidence, *additions)

    @staticmethod
    def _apply_constraint_checks(
        candidates: Sequence[Candidate], result: ToolResult
    ) -> tuple[Candidate, ...]:
        values = result.payload.get("checks")
        if not isinstance(values, list):
            raise AgentExecutorError("check_constraints result is missing checks")
        by_id = {
            item.get("candidate_id"): item
            for item in values
            if isinstance(item, Mapping) and isinstance(item.get("candidate_id"), str)
        }
        updated: list[Candidate] = []
        for candidate in candidates:
            check = by_id.get(candidate.id)
            if check is None:
                raise AgentExecutorError(f"constraint result missing candidate {candidate.id}")
            passed = bool(check.get("passed"))
            violations = tuple(str(item) for item in check.get("violations", ()) if str(item))
            updated.append(
                replace(
                    candidate,
                    constraint_check=ConstraintCheck(
                        passed=passed,
                        violations=() if passed else violations or ("INVALID_CANDIDATE",),
                    ),
                    status=CandidateStatus.GENERATED if passed else CandidateStatus.INVALID,
                )
            )
        return tuple(updated)

    def _apply_evaluations(self, state: DesignState, result: ToolResult) -> DesignState:
        values = result.payload.get("evaluations")
        if not isinstance(values, list):
            raise AgentExecutorError("evaluate_candidates result is missing evaluations")
        by_id = {
            item.get("candidate_id"): item
            for item in values
            if isinstance(item, Mapping) and isinstance(item.get("candidate_id"), str)
        }
        candidates: list[Candidate] = []
        for candidate in state.candidates.candidates:
            evaluation = by_id.get(candidate.id)
            if evaluation is None:
                candidates.append(candidate)
                continue
            external = ExternalEvaluation(
                target_score=float(evaluation["target_score"]),
                secondary_scores=dict(evaluation["secondary_scores"]),
                qualified=bool(evaluation["qualified"]),
                uncertainty=float(evaluation["uncertainty"]),
            )
            candidates.append(
                replace(
                    candidate,
                    tool_predictions={**candidate.tool_predictions, "screening": dict(evaluation)},
                    external_evaluation=external,
                    objective_delta=float(evaluation["objective_delta"]),
                    status=CandidateStatus.SELECTED if external.qualified else CandidateStatus.EVALUATED,
                )
            )
        uncertainty = [
            item.external_evaluation.uncertainty
            for item in candidates
            if item.external_evaluation is not None and item.external_evaluation.uncertainty is not None
        ]
        return state.with_candidates(
            candidates,
            diversity=candidate_diversity(candidates),
            uncertainty=sum(uncertainty) / len(uncertainty)
            if uncertainty
            else state.search.candidate_statistics.uncertainty,
        )

    @staticmethod
    def _merge_candidates(
        existing: Sequence[Candidate], additions: Sequence[Candidate]
    ) -> tuple[Candidate, ...]:
        merged = {item.id: item for item in existing}
        for item in additions:
            merged[item.id] = item
        return tuple(merged.values())

    @staticmethod
    def _append_tool_observations(state: DesignState, results: Sequence[ToolResult]) -> DesignState:
        existing = {item.id for item in (*state.evidence.tool_observations, *state.memory.tool_history)}
        observations: list[ToolObservation] = []
        for index, result in enumerate(results, start=1):
            identifier = f"T{state.search.iteration + 1}_{index}_{result.name}"
            while identifier in existing:
                identifier += "_next"
            observation = ToolObservation(
                id=identifier,
                tool=result.name,
                query=dict(result.query),
                result=dict(result.payload),
                round=state.search.iteration,
            )
            observations.append(observation)
            existing.add(identifier)
        return replace(
            state,
            evidence=replace(
                state.evidence,
                tool_observations=(*state.evidence.tool_observations, *observations),
            ),
            memory=replace(state.memory, tool_history=(*state.memory.tool_history, *observations)),
        )

    @staticmethod
    def _consume_tool_calls(state: DesignState, count: int) -> DesignState:
        if count > state.search.budget.tool_calls_remaining:
            raise AgentExecutorError("tool-call budget exhausted during execution")
        return replace(
            state,
            search=replace(
                state.search,
                budget=replace(
                    state.search.budget,
                    tool_calls_remaining=state.search.budget.tool_calls_remaining - count,
                ),
            ),
        )

    @staticmethod
    def _decision_record(
        state: DesignState, decision: PlannerOutput, results: Sequence[ToolResult]
    ) -> dict[str, Any]:
        return {
            "state_fingerprint_before": state.fingerprint(),
            "action": decision.action.value,
            "reason": decision.reason,
            "active_hypothesis_id": decision.active_hypothesis_id,
            "planned_tools": [item.name for item in decision.tools_to_call],
            "executed_tools": [item.name for item in results],
            "tool_statuses": {item.name: item.status for item in results},
        }

    @staticmethod
    def _checkpoint(path: str | Path | None, state: DesignState) -> None:
        if path is None:
            return
        from single_agent.state import StateStore

        StateStore.save(path, state)


def _suggested_strategy(strategy: EditStrategy) -> SuggestedEditStrategy:
    return SuggestedEditStrategy(
        regions=strategy.regions,
        edit_types=strategy.edit_types,
        property_direction=strategy.property_direction,
    )
