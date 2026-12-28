"""Run fixed-slot planner and evaluator ablations on the main eight cases."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from single_agent.dynamic_budget import DynamicBudgetConfig
from single_agent.executor import AgentExecutor
from single_agent.hybrid import HybridPlanner
from single_agent.model_client import PlannerModelConfig, create_planner_model_client
from single_agent.planner import PlannerAction, PlannerConfig, RuleBasedPlanner
from single_agent.policy import DEFAULT_ALLOWED_TOOLS, PlannerPolicy, PolicyController
from single_agent.proposal_benchmark import (
    AGENT_MAX_ITERATIONS,
    AGENT_TOOL_CALL_BUDGET,
    PROPOSAL_TARGET,
    MeteredModelClient,
    ProposalBenchmarkError,
    _agent_evaluations,
    _agent_proposal_slot_count,
    _agent_proposals,
    _build_method_result,
    _completed_result,
    _evaluate_raw_candidates,
    _write_json_atomic,
    benchmark_cases,
)
from single_agent.proposal_metrics import (
    CASE_IDS,
    DEFAULT_KNOWLEDGE_DB,
    ProposalMetricsError,
    analyze,
)
from single_agent.reasoner import LLMReasoner, LLMReasonerConfig
from single_agent.state import DesignState, StateStore
from single_agent.tools import AmpToolRegistry, ToolContext, ToolResult
from single_agent.tools.amp import (
    CandidateGenerationTool,
    ConstraintCheckingTool,
    MatchedPairKnowledgeTool,
    SequenceAnalysisTool,
    build_amp_tool_registry,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "planner_evaluator_ablation_8case"
METHODS = ("baseline", "no_llm", "no_evaluator")
PROTOCOL_VERSION = "planner_evaluator_ablation_fixed_100_slots_v1"


def _progress(message: str) -> None:
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[{timestamp}] {message}", file=sys.stderr, flush=True)


class NoEvaluatorScreeningTool:
    """Preserve the generation tool contract without exposing model feedback."""

    name = "evaluate_candidates"

    def run(self, context: ToolContext) -> ToolResult:
        return ToolResult(
            name=self.name,
            status="SUPPRESSED_FOR_ABLATION",
            query={
                "candidate_count": len(context.candidates),
                "ablation": "no_evaluator",
            },
            payload={"evaluations": [], "feedback_suppressed": True},
        )


class NoEvaluatorPolicyController(PolicyController):
    """Hide actions that require evaluator results from the LLM reasoner."""

    def __init__(
        self,
        config: PlannerConfig | None = None,
        *,
        allowed_tool_names: tuple[str, ...] = DEFAULT_ALLOWED_TOOLS,
        unrestricted_actions: bool = False,
    ) -> None:
        super().__init__(config, allowed_tool_names=allowed_tool_names)
        self.unrestricted_actions = unrestricted_actions

    @staticmethod
    def _structural_stagnation_rounds(state: DesignState) -> int:
        trailing_empty = 0
        for observation in reversed(state.memory.tool_history):
            if observation.tool != "generate_candidates":
                continue
            candidates = (
                observation.result.get("candidates")
                if isinstance(observation.result, Mapping)
                else None
            )
            # ToolObservation stores the payload, not ToolResult.status. An empty
            # candidate list already identifies both NO_CANDIDATES and NO_CAPACITY.
            if not candidates:
                trailing_empty += 1
            else:
                break
        return trailing_empty

    def evaluate(self, state: DesignState) -> PlannerPolicy:
        policy = super().evaluate(state)
        if policy.terminal_reason is not None:
            return policy
        if not self.unrestricted_actions:
            excluded = {PlannerAction.VERIFY, PlannerAction.REFINE}
            # Without evaluator scores, best-delta stagnation is structurally zero and
            # must not trigger repeated scientific reanalysis. Keep the initial
            # analysis path, then spend the remaining iteration budget on proposals.
            if state.evidence.baseline_features and policy.eligible_hypothesis_ids:
                excluded.update({PlannerAction.ANALYZE, PlannerAction.REANALYZE})
            allowed = tuple(
                action
                for action in policy.allowed_actions
                if action not in excluded
            )
            if not allowed:
                return replace(
                    policy,
                    allowed_actions=(PlannerAction.STOP,),
                    terminal_reason="No evaluator-independent search action remains.",
                    refinable_candidate_ids=(),
                )
            return replace(policy, allowed_actions=allowed, refinable_candidate_ids=())

        # Symmetric no-evaluator mode: only VERIFY (which invokes the disabled
        # evaluator on existing candidates) is omitted. REFINE, GENERATE,
        # DIVERSIFY, ANALYZE, and REANALYZE remain available under the exact
        # same parsimony gate and structural stagnation semantics.
        allowed_list = [
            action
            for action in policy.allowed_actions
            if action is not PlannerAction.VERIFY
        ]
        if (
            PlannerAction.REANALYZE in allowed_list
            and state.evidence.baseline_features
            and policy.eligible_hypothesis_ids
            and self._structural_stagnation_rounds(state) < self.config.stagnation_limit
        ):
            allowed_list = [action for action in allowed_list if action is not PlannerAction.REANALYZE]

        allocation_payload = policy.dynamic_budget_allocation
        if self.config.parsimony_mode:
            consumed = int(allocation_payload.get("consumed_slots", 0))
            exceptions = set(allocation_payload.get("exceptions", ()))
            gate_open = (
                consumed >= self.config.single_edit_min_slots
                or "legal_space_exhausted" in exceptions
            )
        else:
            gate_open = True

        if (
            gate_open
            and state.evidence.baseline_features
            and policy.eligible_hypothesis_ids
            and self._automatic_generation_available(state)
        ):
            refinable_pool = tuple(
                candidate.id
                for candidate in state.candidates.candidates
                if candidate.constraint_check.passed
                and 0 < len(candidate.operations) < state.task.hard_constraints.max_edits
            )
        else:
            refinable_pool = ()

        if (
            refinable_pool
            and state.evidence.baseline_features
            and policy.eligible_hypothesis_ids
            and PlannerAction.REFINE not in allowed_list
        ):
            allowed_list.append(PlannerAction.REFINE)

        allowed = tuple(allowed_list)
        if not allowed:
            return replace(
                policy,
                allowed_actions=(PlannerAction.STOP,),
                terminal_reason="No evaluator-independent search action remains.",
                refinable_candidate_ids=(),
            )
        return replace(policy, allowed_actions=allowed, refinable_candidate_ids=refinable_pool)


class NoEvaluatorReasoner(LLMReasoner):
    """Tell the planner that the evaluator-shaped call yields no observations."""

    SYSTEM_PROMPT = LLMReasoner.SYSTEM_PROMPT + """
Ablation protocol: Jiayifilter and every other candidate evaluator are disabled during search.
The evaluate_candidates entry required after a generation action is an interface placeholder: it
returns no scores, rankings, qualification labels, or scientific feedback. VERIFY and REFINE are
not available. Base decisions only on the task, retrieved knowledge, hard constraints, and the
structural identities of previously generated candidates. Do not infer candidate quality from the
absence of evaluator output."""

    UNRESTRICTED_ABLATION_PROMPT = """
Ablation protocol: Jiayifilter and every other candidate evaluator are disabled during search.
The evaluate_candidates entry required after a generation action is an interface placeholder: it
returns no scores, rankings, qualification labels, or scientific feedback. VERIFY is not available
because it only invokes the disabled evaluator; ANALYZE, REANALYZE, GENERATE, DIVERSIFY, and REFINE
are available whenever listed in policy.allowed_actions. Base decisions (including whether to
continue single-edit exploration or REFINE a previously generated single-edit candidate from
policy.refinable_candidate_ids) only on the task, retrieved knowledge, synthetic parsimony, hard
constraints, and the structural identities of previously generated candidates. Do not infer
candidate quality from the absence of evaluator output."""

    def __init__(
        self,
        model_client,
        *,
        config: LLMReasonerConfig | None = None,
        schema: dict[str, Any] | None = None,
        unrestricted_actions: bool = False,
    ) -> None:
        super().__init__(model_client, config=config, schema=schema)
        if unrestricted_actions:
            self.SYSTEM_PROMPT = LLMReasoner.SYSTEM_PROMPT + self.UNRESTRICTED_ABLATION_PROMPT


def _planner_config() -> PlannerConfig:
    return PlannerConfig(
        diversity_threshold=0.30,
        max_uncertainty=1.0,
        stagnation_limit=8,
        generate_budget=20,
        refine_budget=20,
        diversify_budget=20,
    )


def _no_evaluator_registry(
    *,
    budget_config: DynamicBudgetConfig | None = None,
) -> AmpToolRegistry:
    return AmpToolRegistry(
        (
            SequenceAnalysisTool(),
            MatchedPairKnowledgeTool(),
            CandidateGenerationTool(budget_config=budget_config),
            ConstraintCheckingTool(),
            NoEvaluatorScreeningTool(),
        )
    )


def _method_directory(output_root: Path, case_id: str, method: str) -> Path:
    return output_root / "cases" / case_id / method


def _initial_state(case: Mapping[str, Any], checkpoint: Path) -> DesignState:
    if checkpoint.is_file():
        return StateStore.load(checkpoint)
    source = StateStore.load(Path(str(case["state"])))
    state = DesignState.initial(
        source.task,
        max_iterations=AGENT_MAX_ITERATIONS,
        tool_call_budget=AGENT_TOOL_CALL_BUDGET,
    )
    StateStore.save(checkpoint, state)
    return state


def run_case(
    case: Mapping[str, Any],
    output_root: Path,
    method: str,
    model_config: PlannerModelConfig,
    *,
    reasoner_config: LLMReasonerConfig | None = None,
    planner_config: PlannerConfig | None = None,
    unrestricted_no_evaluator: bool = False,
) -> dict[str, Any]:
    if method not in METHODS:
        raise ProposalBenchmarkError(f"unknown ablation method: {method}")
    directory = _method_directory(output_root, str(case["case_id"]), method)
    result_path = directory / "result.json"
    completed = _completed_result(result_path)
    if completed is not None:
        return completed
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "state.json"
    state = _initial_state(case, checkpoint)
    config = planner_config or _planner_config()
    budget_config = (
        DynamicBudgetConfig(
            slot_budget=config.slot_budget,
            minimum_evaluated_per_type=config.minimum_evaluated_per_type,
            max_type_share=config.max_type_share,
            max_batch_size=config.max_generation_batch,
            parsimony_mode=config.parsimony_mode,
            single_edit_min_slots=config.single_edit_min_slots,
            edit_complexity_penalty=config.edit_complexity_penalty,
        )
        if config.parsimony_mode
        else None
    )

    metered: MeteredModelClient | None = None
    if method == "no_llm":
        planner = RuleBasedPlanner(config)
        executor = AgentExecutor(
            tool_registry=build_amp_tool_registry(budget_config=budget_config)
            if budget_config is not None
            else None
        )
    else:
        metered = MeteredModelClient(
            create_planner_model_client(model_config),
            directory / "model-calls.json",
            purpose=f"{method}_planner",
        )
        policy = (
            NoEvaluatorPolicyController(
                config,
                unrestricted_actions=unrestricted_no_evaluator,
            )
            if method == "no_evaluator"
            else PolicyController(config)
        )
        reasoner = (
            NoEvaluatorReasoner(
                metered,
                config=reasoner_config or LLMReasonerConfig(),
                unrestricted_actions=unrestricted_no_evaluator,
            )
            if method == "no_evaluator"
            else LLMReasoner(metered, config=reasoner_config or LLMReasonerConfig())
        )
        planner = HybridPlanner(reasoner, policy_controller=policy)
        executor = AgentExecutor(
            tool_registry=(
                _no_evaluator_registry(budget_config=budget_config)
                if method == "no_evaluator"
                else (
                    build_amp_tool_registry(budget_config=budget_config)
                    if budget_config is not None
                    else None
                )
            )
        )

    proposal_slots = _agent_proposal_slot_count(state)
    while proposal_slots < PROPOSAL_TARGET and state.search.budget.remaining_iterations > 0:
        decision = planner.plan(state)
        if decision.action in {
            PlannerAction.GENERATE,
            PlannerAction.REFINE,
            PlannerAction.DIVERSIFY,
        }:
            decision = replace(
                decision,
                generation_budget=min(
                    decision.generation_budget,
                    PROPOSAL_TARGET - proposal_slots,
                ),
            )
        execution = executor.execute(state, decision, checkpoint_path=checkpoint)
        state = execution.state
        proposal_slots = _agent_proposal_slot_count(state)
        if execution.terminal:
            break

    proposals = _agent_proposals(state)
    evaluation_path = directory / "evaluations.json"
    if method == "no_evaluator":
        evaluations, posthoc_calls = _evaluate_raw_candidates(
            state,
            state.candidates.candidates,
            evaluation_path,
        )
    else:
        evaluations = _agent_evaluations(state.candidates.candidates)
        posthoc_calls = 0
        _write_json_atomic(
            evaluation_path,
            {
                "evaluations": evaluations,
                "tool_call_count": 0,
                "evaluation_timing": "in_loop",
            },
        )

    placeholder_calls = sum(
        observation.tool == "evaluate_candidates"
        for observation in state.memory.tool_history
    ) if method == "no_evaluator" else 0
    actual_search_calls = len(state.memory.tool_history) - placeholder_calls
    model_records = metered.records if metered is not None else ()
    result = _build_method_result(
        case,
        method=method,
        proposals=proposals,
        candidates=state.candidates.candidates,
        evaluations=evaluations,
        model_records=model_records,
        tool_call_count=actual_search_calls + posthoc_calls,
        extra={
            "state": str(checkpoint),
            "evaluations": str(evaluation_path),
            "state_fingerprint": state.fingerprint(),
            "planner_iterations": state.search.iteration,
            "planner_safety_limit": AGENT_MAX_ITERATIONS,
            "tool_call_safety_limit": AGENT_TOOL_CALL_BUDGET,
            "proposal_accounting": "REQUESTED_GENERATION_SLOTS",
            "search_evaluator_feedback": method != "no_evaluator",
            "search_model_calls_enabled": method != "no_llm",
            "search_tool_call_count": actual_search_calls,
            "suppressed_evaluator_interface_calls": placeholder_calls,
            "posthoc_evaluator_tool_call_count": posthoc_calls,
        },
    )
    _write_json_atomic(result_path, result)
    return result


def _protocol(model_config: PlannerModelConfig) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "cases": list(CASE_IDS),
        "methods": list(METHODS),
        "proposal_slots_per_case_method": PROPOSAL_TARGET,
        "model": model_config.model,
        "reasoning_effort": model_config.reasoning_effort,
        "planner_max_output_tokens": model_config.max_output_tokens,
        "planner_max_iterations": AGENT_MAX_ITERATIONS,
        "planner_tool_call_budget": AGENT_TOOL_CALL_BUDGET,
        "no_evaluator_definition": (
            "Jiayifilter feedback is suppressed during search; the frozen evaluator is applied "
            "only after all proposal slots have been consumed."
        ),
    }


def _ensure_protocol(output_root: Path, model_config: PlannerModelConfig) -> None:
    path = output_root / "protocol.json"
    expected = _protocol(model_config)
    if path.is_file():
        current = json.loads(path.read_text(encoding="utf-8"))
        if current != expected:
            raise ProposalBenchmarkError(
                f"output root contains a different ablation protocol: {path}"
            )
        return
    _write_json_atomic(path, expected)


def build_report(
    output_root: Path,
    *,
    knowledge_db: Path = DEFAULT_KNOWLEDGE_DB,
) -> dict[str, Any]:
    return analyze(
        output_root,
        output_root / "metrics",
        knowledge_db,
        case_ids=CASE_IDS,
        methods=METHODS,
        analysis_id=PROTOCOL_VERSION,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m single_agent.ablation_benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    run.add_argument("--method", choices=(*METHODS, "all"), default="all")
    run.add_argument("--case", dest="case_ids", action="append")
    run.add_argument("--knowledge-db", type=Path, default=DEFAULT_KNOWLEDGE_DB)
    report = subparsers.add_parser("report")
    report.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    report.add_argument("--knowledge-db", type=Path, default=DEFAULT_KNOWLEDGE_DB)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "report":
            result = build_report(args.output_root, knowledge_db=args.knowledge_db)
            print(json.dumps(result["methods"], ensure_ascii=False, indent=2, sort_keys=True))
            return 0

        selected = tuple(dict.fromkeys(args.case_ids or CASE_IDS))
        unknown = sorted(set(selected) - set(CASE_IDS))
        if unknown:
            raise ProposalBenchmarkError(
                f"ablation only supports C2-C6 and C8-C10; unknown cases: {unknown}"
            )
        model_config = PlannerModelConfig.from_env()
        _ensure_protocol(args.output_root, model_config)
        methods = METHODS if args.method == "all" else (args.method,)
        cases = {str(case["case_id"]): case for case in benchmark_cases()}
        completed = [
            _run_case_with_progress(
                cases[case_id], args.output_root, method, model_config
            )
            for case_id in selected
            for method in methods
        ]
        payload: dict[str, Any] = {
            "completed": [
                {
                    "case_id": item["case"]["case_id"],
                    "method": item["method"],
                    "proposal_count": item["proposal_count"],
                }
                for item in completed
            ]
        }
        if selected == CASE_IDS and methods == METHODS:
            summary = build_report(args.output_root, knowledge_db=args.knowledge_db)
            payload["metrics"] = summary["methods"]
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (OSError, ProposalBenchmarkError, ProposalMetricsError, ValueError) as exc:
        print(f"error: {exc}", file=__import__("sys").stderr)
        return 2


def _run_case_with_progress(
    case: Mapping[str, Any],
    output_root: Path,
    method: str,
    model_config: PlannerModelConfig,
) -> dict[str, Any]:
    case_id = str(case["case_id"])
    _progress(f"Starting {case_id}/{method}")
    result = run_case(case, output_root, method, model_config)
    _progress(
        f"Completed {case_id}/{method}: "
        f"{result['unique_valid_candidate_count']} unique valid candidates"
    )
    return result


if __name__ == "__main__":
    raise SystemExit(main())
