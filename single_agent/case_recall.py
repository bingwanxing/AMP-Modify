"""Prepare, complete, and report the leakage-isolated C2-C10 recall benchmark."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from generation.combiner import normalize_operations, operation_semantic_fingerprint
from generation.modification_events import modification_event_from_operation
from generation.validator import GenerationRuleValidator
from single_agent.executor import AgentExecutor, AgentExecutorError, candidate_diversity
from single_agent.planner import (
    EditStrategy,
    HypothesisUpdate,
    HypothesisUpdateKind,
    PlannerAction,
    PlannerOutput,
    required_tool_requests,
)
from single_agent.policy import PolicyController
from single_agent.state import (
    Candidate,
    DesignState,
    GenerationRequirement,
    HardConstraints,
    ObjectiveDirection,
    ObjectiveSpec,
    ParentChemicalContext,
    SecondaryDirection,
    SecondaryObjective,
    StateStore,
    TaskSpec,
)
from single_agent.tools import ToolContext
from single_agent.tools.amp import CandidateGenerationTool
from smiles.compiler import CandidateStructureCompiler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "single_agent" / "examples" / "literature_case_recall.json"
DEFAULT_STATE_DIR = ROOT / "single_agent" / "examples"
DEFAULT_OUTPUT_ROOT = ROOT / "outputs"
FILL_REASON_PREFIX = "[CASE_RECALL_TARGET_AGNOSTIC_FILL]"
CASE_MAX_ITERATIONS = 20
CASE_TOOL_CALL_BUDGET = 60


class CaseRecallError(RuntimeError):
    """Raised when a benchmark definition or persisted result is invalid."""


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    cases = value.get("cases")
    if not isinstance(cases, list) or [item.get("case_id") for item in cases] != [
        f"C{index}" for index in range(2, 11)
    ]:
        raise CaseRecallError("case recall manifest must contain C2-C10 in order")
    return value


def state_filename(case: Mapping[str, Any]) -> str:
    return f"case{str(case['case_id'])[1:]}_{_slug(str(case['parent_name']))}_state.json"


def output_directory(case: Mapping[str, Any], output_root: Path = DEFAULT_OUTPUT_ROOT) -> Path:
    return output_root / f"single_agent_case{str(case['case_id'])[1:]}_100"


def prepare_states(
    manifest_path: Path,
    state_dir: Path,
    *,
    max_iterations: int = CASE_MAX_ITERATIONS,
    tool_call_budget: int = CASE_TOOL_CALL_BUDGET,
) -> list[dict[str, Any]]:
    manifest = load_manifest(manifest_path)
    compiler = CandidateStructureCompiler()
    prepared: list[dict[str, Any]] = []
    for case in manifest["cases"]:
        inherited = [dict(item) for item in case["inherited_operations"]]
        parent_context = None
        if inherited:
            parent = compiler.compile_operations(
                case["parent_sequence"],
                inherited,
                max_operations=len(inherited),
            )
            parent_context = ParentChemicalContext(
                isomeric_smiles=parent.isomeric_smiles,
                modification_events=tuple(
                    modification_event_from_operation(item) for item in inherited
                ),
                reconstruction_operations=tuple(inherited),
            )
        task = TaskSpec(
            source_sequence=case["parent_sequence"],
            target_family=case["target_family"],
            objective=ObjectiveSpec(
                property="antimicrobial_activity",
                direction=ObjectiveDirection.IMPROVE,
                target_delta=None,
            ),
            secondary_objectives=tuple(
                SecondaryObjective(
                    property=item["property"],
                    direction=SecondaryDirection(item["direction"]),
                    weight=float(item["weight"]),
                )
                for item in case["secondary_objectives"]
            ),
            hard_constraints=HardConstraints(
                max_edits=int(case["max_edits"]),
                allowed_edit_types=("ALL_EXECUTABLE_MODIFICATIONS",),
                forbidden_residues=(),
                length_range=(len(case["parent_sequence"]), len(case["parent_sequence"])),
            ),
            generation_requirement=GenerationRequirement(
                min_candidates=int(manifest["candidate_target"]),
                desired_candidates=int(manifest["candidate_target"]),
            ),
            parent_chemical_context=parent_context,
        )
        state = DesignState.initial(
            task,
            max_iterations=max_iterations,
            tool_call_budget=tool_call_budget,
        )
        target = state_dir / state_filename(case)
        StateStore.save(target, state)
        prepared.append(
            {
                "case_id": case["case_id"],
                "state": str(target),
                "state_fingerprint": state.fingerprint(),
            }
        )
    return prepared


def fill_candidate_pool(
    state_path: Path,
    output_path: Path,
    *,
    target_count: int = 100,
    max_steps: int = 4,
) -> dict[str, Any]:
    state = StateStore.load(state_path)
    previous_summary = _load_optional_json(output_path.parent / "fill-summary.json")
    raw_initial_count = state.search.candidate_statistics.num_generated
    state, overflow_count = _cap_candidate_pool(state, target_count)
    initial_count = state.search.candidate_statistics.num_generated
    raw_autonomous_count = int(
        previous_summary.get(
            "raw_autonomous_candidate_count",
            previous_summary.get("autonomous_candidate_count", raw_initial_count),
        )
    )
    autonomous_count = int(
        min(raw_autonomous_count, initial_count)
    )
    prior_fill_count = initial_count - autonomous_count
    prior_fill_steps = int(previous_summary.get("fill_steps", 0))
    state, budget_extension = _ensure_completion_budget(state, target_count)
    executor = AgentExecutor()
    generator = CandidateGenerationTool()
    tried_sources: set[str] = set()
    steps = 0
    stop_reason = "TARGET_REACHED" if initial_count >= target_count else "NO_FILL_ACTION"

    while state.search.candidate_statistics.num_generated < target_count and steps < max_steps:
        if state.search.budget.remaining_iterations == 0:
            stop_reason = "ITERATION_BUDGET_EXHAUSTED"
            break
        if state.search.budget.tool_calls_remaining < 3:
            stop_reason = "TOOL_BUDGET_EXHAUSTED"
            break
        hypothesis_id = _active_hypothesis_id(state)
        if hypothesis_id is None:
            stop_reason = "NO_ACTIVE_HYPOTHESIS"
            break
        budget = min(20, target_count - state.search.candidate_statistics.num_generated)
        decision = _fill_decision(
            state,
            action=PlannerAction.GENERATE,
            hypothesis_id=hypothesis_id,
            source_candidate_id=None,
            generation_budget=budget,
        )
        preview = generator.run(ToolContext(state, decision, hypothesis_id))
        if not preview.payload.get("candidates"):
            decision = None
            for source in _refinement_sources(state, tried_sources):
                proposal = _fill_decision(
                    state,
                    action=PlannerAction.REFINE,
                    hypothesis_id=hypothesis_id,
                    source_candidate_id=source.id,
                    generation_budget=budget,
                )
                preview = generator.run(
                    ToolContext(state, proposal, hypothesis_id)
                )
                if preview.payload.get("candidates"):
                    decision = proposal
                    break
                tried_sources.add(source.id)
        if decision is None:
            stop_reason = "UNIQUE_OPERATION_SPACE_EXHAUSTED"
            break
        before = state.search.candidate_statistics.num_generated
        state = executor.execute(state, decision, checkpoint_path=output_path).state
        steps += 1
        if state.search.candidate_statistics.num_generated <= before:
            stop_reason = "NO_CANDIDATE_PROGRESS"
            break
        stop_reason = (
            "TARGET_REACHED"
            if state.search.candidate_statistics.num_generated >= target_count
            else "MAX_FILL_STEPS_REACHED"
        )

    StateStore.save(output_path, state)
    summary = {
        "status": stop_reason,
        "state": str(output_path),
        "state_fingerprint": state.fingerprint(),
        "autonomous_candidate_count": autonomous_count,
        "raw_autonomous_candidate_count": raw_autonomous_count,
        "fill_candidate_count": (
            prior_fill_count
            + state.search.candidate_statistics.num_generated
            - initial_count
        ),
        "final_candidate_count": state.search.candidate_statistics.num_generated,
        "discarded_overflow_candidate_count": int(
            previous_summary.get("discarded_overflow_candidate_count", 0)
        )
        + overflow_count,
        "fill_steps": prior_fill_steps + steps,
        "completion_budget_extension": budget_extension
        or previous_summary.get("completion_budget_extension")
        or _stored_budget_extension(state),
        "target_candidate_count": target_count,
    }
    _write_json_atomic(output_path.parent / "fill-summary.json", summary)
    return summary


def _cap_candidate_pool(
    state: DesignState, target_count: int
) -> tuple[DesignState, int]:
    overflow_count = state.search.candidate_statistics.num_generated - target_count
    if overflow_count <= 0:
        return state, 0
    kept = state.candidates.candidates[:target_count]
    uncertainties = [
        item.external_evaluation.uncertainty
        for item in kept
        if item.external_evaluation is not None
        and item.external_evaluation.uncertainty is not None
    ]
    updated = state.with_candidates(
        kept,
        diversity=candidate_diversity(kept),
        uncertainty=(
            sum(uncertainties) / len(uncertainties)
            if uncertainties
            else state.search.candidate_statistics.uncertainty
        ),
    )
    return (
        updated.record_decision(
            {
                "action": "CAP_CASE_RECALL_CANDIDATE_POOL",
                "reason": "Keep the first 100 unique candidates in generation order.",
                "candidate_count_before": target_count + overflow_count,
                "candidate_count_after": target_count,
                "discarded_overflow_candidate_count": overflow_count,
            }
        ),
        overflow_count,
    )


def _ensure_completion_budget(
    state: DesignState, target_count: int
) -> tuple[DesignState, dict[str, int] | None]:
    if (
        state.search.candidate_statistics.num_generated >= target_count
        or state.search.budget.max_iterations >= CASE_MAX_ITERATIONS
    ):
        return state, None
    old_max = state.search.budget.max_iterations
    added_iterations = CASE_MAX_ITERATIONS - old_max
    updated_budget = replace(
        state.search.budget,
        max_iterations=CASE_MAX_ITERATIONS,
        remaining_iterations=state.search.budget.remaining_iterations + added_iterations,
        tool_calls_remaining=state.search.budget.tool_calls_remaining + 10,
    )
    updated = replace(state, search=replace(state.search, budget=updated_budget))
    updated = updated.record_decision(
        {
            "action": "EXTEND_CASE_RECALL_COMPLETION_BUDGET",
            "reason": "The pre-registered 16-iteration pilot budget did not reach 100 candidates.",
            "old_max_iterations": old_max,
            "new_max_iterations": CASE_MAX_ITERATIONS,
            "added_tool_calls": 10,
            "target_candidate_count": target_count,
        }
    )
    return updated, {
        "old_max_iterations": old_max,
        "new_max_iterations": CASE_MAX_ITERATIONS,
        "added_tool_calls": 10,
    }


def _stored_budget_extension(state: DesignState) -> Mapping[str, int] | None:
    for decision in reversed(state.memory.decision_history):
        if decision.get("action") == "EXTEND_CASE_RECALL_COMPLETION_BUDGET":
            return {
                "old_max_iterations": int(decision["old_max_iterations"]),
                "new_max_iterations": int(decision["new_max_iterations"]),
                "added_tool_calls": int(decision["added_tool_calls"]),
            }
    return None


def build_reports(
    manifest_path: Path,
    output_root: Path,
    *,
    require_all_states: bool = True,
    fallback_output_root: Path | None = None,
    protocol: str = "mixed",
) -> dict[str, Any]:
    if protocol not in {"mixed", "autonomous"}:
        raise CaseRecallError("report protocol must be mixed or autonomous")
    manifest = load_manifest(manifest_path)
    reports: list[dict[str, Any]] = []
    missing: list[str] = []
    for case in manifest["cases"]:
        report_directory = output_directory(case, output_root)
        source_directory = report_directory
        state_path = source_directory / "final-state.json"
        if (
            not state_path.is_file()
            and fallback_output_root is not None
        ):
            source_directory = output_directory(case, fallback_output_root)
            state_path = source_directory / "final-state.json"
        if not state_path.is_file():
            missing.append(case["case_id"])
            continue
        state = StateStore.load(state_path)
        fill_summary = _load_optional_json(source_directory / "fill-summary.json")
        report = _case_report(
            case,
            state,
            state_path,
            fill_summary,
            protocol=protocol,
        )
        _write_json_atomic(report_directory / "recall-report.json", report)
        reports.append(report)
    if missing and require_all_states:
        raise CaseRecallError(f"missing final states for cases: {missing}")
    summary = {
        "benchmark_id": manifest["benchmark_id"],
        "protocol": protocol,
        "candidate_target": manifest["candidate_target"],
        "case_count": len(reports),
        "completed_pool_count": sum(
            item["candidate_pool"]["target_status"] == "PASS" for item in reports
        ),
        "operation_recall_pass_count": sum(
            item["case_recall"]["recall_status"] == "PASS" for item in reports
        ),
        "operation_recall_rate": (
            sum(item["case_recall"]["recall_status"] == "PASS" for item in reports)
            / len(reports)
            if reports
            else None
        ),
        "task_direction_match_count": sum(
            item["case_recall"]["task_direction_status"] == "MATCH" for item in reports
        ),
        "literature_direction_match_count": sum(
            item["case_recall"]["literature_direction_status"] == "MATCH" for item in reports
        ),
        "missing_cases": missing,
        "cases": [
            {
                "case_id": item["case"]["case_id"],
                "candidate_count": item["candidate_pool"]["generated_count"],
                "qualified_count": item["candidate_pool"]["qualified_count"],
                "autonomous_candidate_count": item["candidate_pool"][
                    "autonomous_candidate_count"
                ],
                "target_agnostic_fill_count": item["candidate_pool"][
                    "target_agnostic_fill_count"
                ],
                "discarded_overflow_candidate_count": item["candidate_pool"][
                    "discarded_overflow_candidate_count"
                ],
                "recall_status": item["case_recall"]["recall_status"],
                "effect_direction": item["case_recall"]["effect_direction"],
                "pair_probabilities": item["case_recall"]["pair_probabilities"],
                "objective_delta": item["case_recall"]["objective_delta"],
                "objective_delta_rank": item["case_recall"]["global_objective_delta_rank"],
                "qualified": item["case_recall"]["qualified"],
                "literature_direction_status": item["case_recall"][
                    "literature_direction_status"
                ],
            }
            for item in reports
        ],
    }
    benchmark_dir = output_root / "single_agent_cases_2_10_100"
    _write_json_atomic(benchmark_dir / "summary.json", summary)
    _write_text_atomic(
        benchmark_dir / "REPORT.md",
        _markdown_report(manifest, reports, summary, protocol=protocol),
    )
    return summary


def _case_report(
    case: Mapping[str, Any],
    state: DesignState,
    state_path: Path,
    fill_summary: Mapping[str, Any],
    *,
    protocol: str,
) -> dict[str, Any]:
    expected = normalize_operations(
        GenerationRuleValidator(),
        case["parent_sequence"],
        [dict(item) for item in case["expected_operations"]],
        min_operations=1,
        max_operations=len(case["expected_operations"]),
    )
    expected_signature = operation_semantic_fingerprint(expected)
    exact = [
        candidate
        for candidate in state.candidates.candidates
        if operation_semantic_fingerprint(candidate.operations) == expected_signature
    ]
    ranked = sorted(
        (
            candidate
            for candidate in state.candidates.candidates
            if candidate.objective_delta is not None
        ),
        key=lambda item: (-float(item.objective_delta), item.id),
    )
    candidate = exact[0] if exact else None
    rank = ranked.index(candidate) + 1 if candidate in ranked else None
    evaluation = candidate.external_evaluation if candidate is not None else None
    screening = (
        candidate.tool_predictions.get("screening", {}) if candidate is not None else {}
    )
    direction = screening.get("effect_direction") if isinstance(screening, Mapping) else None
    pair_probabilities = (
        {
            label: evaluation.secondary_scores.get(f"pair_{label}_probability")
            for label in ("improve", "neutral", "worsen")
        }
        if evaluation is not None
        else None
    )
    histogram: dict[str, int] = {}
    for item in state.candidates.candidates:
        key = str(item.edit_distance)
        histogram[key] = histogram.get(key, 0) + 1
    total = state.search.candidate_statistics.num_generated
    target = state.task.generation_requirement.desired_candidates
    return {
        "status": "COMPLETED" if total == target else "INCOMPLETE_POOL",
        "protocol": protocol,
        "case": {
            "case_id": case["case_id"],
            "parent_name": case["parent_name"],
            "modified_name": case["modified_name"],
            "parent_sequence": case["parent_sequence"],
            "parent_termini": case["parent_termini"],
            "expected_operations": list(expected),
            "literature_effect_direction": case["literature_effect_direction"],
        },
        "candidate_pool": {
            "generated_count": total,
            "valid_count": state.search.candidate_statistics.num_valid,
            "qualified_count": state.search.candidate_statistics.num_qualified,
            "unique_candidate_id_count": len(
                {item.id for item in state.candidates.candidates}
            ),
            "unique_operation_signature_count": len(
                {
                    operation_semantic_fingerprint(item.operations)
                    for item in state.candidates.candidates
                }
            ),
            "edit_distance_histogram": histogram,
            "autonomous_candidate_count": int(
                fill_summary.get("autonomous_candidate_count", total)
            ),
            "raw_autonomous_candidate_count": int(
                fill_summary.get("raw_autonomous_candidate_count", total)
            ),
            "target_agnostic_fill_count": int(fill_summary.get("fill_candidate_count", 0)),
            "discarded_overflow_candidate_count": int(
                fill_summary.get("discarded_overflow_candidate_count", 0)
            ),
            "target_count": target,
            "target_status": "PASS" if total == target else "FAIL",
        },
        "case_recall": {
            "recall_definition": "EXACT_OPERATION_MATCH",
            "recall_status": "PASS" if exact else "FAIL",
            "exact_match_count": len(exact),
            "candidate_id": candidate.id if candidate is not None else None,
            "effect_direction": direction,
            "pair_probabilities": pair_probabilities,
            "objective_delta": candidate.objective_delta if candidate is not None else None,
            "global_objective_delta_rank": rank,
            "qualified": evaluation.qualified if evaluation is not None else None,
            "task_direction": state.task.objective.direction.value,
            "task_direction_status": (
                "MATCH"
                if direction == state.task.objective.direction.value
                else "MISMATCH"
                if direction is not None
                else "NOT_RECALLED"
            ),
            "literature_direction_status": (
                "MATCH"
                if direction == case["literature_effect_direction"]
                else "MISMATCH"
                if direction is not None
                else "NOT_RECALLED"
            ),
            "target_score": evaluation.target_score if evaluation is not None else None,
            "uncertainty": evaluation.uncertainty if evaluation is not None else None,
        },
        "search": {
            "target_family": state.task.target_family,
            "max_edits": state.task.hard_constraints.max_edits,
            "final_iteration": state.search.iteration,
            "remaining_iterations": state.search.budget.remaining_iterations,
            "tool_calls_used": len(state.memory.tool_history),
        },
        "final_state": {
            "path": str(state_path),
            "state_fingerprint": state.fingerprint(),
        },
        "limitations": [
            "Recall checks only whether the exact literature operation set appears in the 100-candidate pool.",
            "Pair direction and objective_delta describe the frozen antimicrobial head, not stability or safety endpoints.",
            (
                "Every retained candidate was generated through a Planner-selected action; no deterministic fill was used."
                if protocol == "autonomous"
                else "Target-agnostic fill restores the full executable operation space but never names the expected case operation."
            ),
            "Scores are frozen-model predictions, not experimental MIC, HC50, IC50, or stability measurements.",
        ],
    }


def _fill_decision(
    state: DesignState,
    *,
    action: PlannerAction,
    hypothesis_id: str,
    source_candidate_id: str | None,
    generation_budget: int,
) -> PlannerOutput:
    return PlannerOutput(
        action=action,
        diagnosis="The benchmark pool has fewer than 100 unique candidates.",
        reason=(
            f"{FILL_REASON_PREFIX} Restore the full task-allowed operation space without using "
            "the hidden literature target."
        ),
        active_hypothesis_id=hypothesis_id,
        new_hypothesis=None,
        information_need=(),
        tools_to_call=required_tool_requests(action),
        hypothesis_update=HypothesisUpdate(
            kind=HypothesisUpdateKind.NONE,
            hypothesis_id=None,
            rationale="Candidate-pool completion does not change the scientific hypothesis.",
        ),
        edit_strategy=EditStrategy(
            source_candidate_id=source_candidate_id,
            regions=("ALL",),
            edit_types=("ALL_EXECUTABLE_MODIFICATIONS",),
            property_direction={
                state.task.objective.property: state.task.objective.direction.value
            },
        ),
        generation_budget=generation_budget,
        selection_policy=PolicyController().evaluate(state).selection_policy,
    )


def _active_hypothesis_id(state: DesignState) -> str | None:
    for status in ("active", "supported"):
        for item in state.hypotheses:
            if item.status.value == status:
                return item.id
    return None


def _refinement_sources(
    state: DesignState, tried_sources: set[str]
) -> list[Candidate]:
    return sorted(
        (
            item
            for item in state.candidates.candidates
            if item.id not in tried_sources
            and item.external_evaluation is not None
            and item.external_evaluation.qualified
            and item.edit_distance < state.task.hard_constraints.max_edits
        ),
        key=lambda item: (
            -item.edit_distance,
            -(item.objective_delta if item.objective_delta is not None else float("-inf")),
            item.id,
        ),
    )


def _slug(value: str) -> str:
    pieces = "".join(
        character.lower() if character.isalnum() else "_" for character in value
    )
    return "_".join(part for part in pieces.split("_") if part)


def _load_optional_json(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, Mapping) else {}


def _markdown_report(
    manifest: Mapping[str, Any],
    reports: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    *,
    protocol: str,
) -> str:
    recalled = [
        report["case"]["case_id"]
        for report in reports
        if report["case_recall"]["recall_status"] == "PASS"
    ]
    ranks = [
        report["case_recall"]["global_objective_delta_rank"]
        for report in reports
        if report["case_recall"]["global_objective_delta_rank"] is not None
    ]
    completed = summary["completed_pool_count"]
    result_sentence = (
        f"All {len(reports)} case pools contain exactly {manifest['candidate_target']} unique operation signatures."
        if completed == len(reports)
        else f"{completed}/{len(reports)} case pools reached exactly {manifest['candidate_target']} unique operation signatures."
    )
    lines = [
        (
            "# Autonomous Single-Agent Literature Case Recall: C2-C10"
            if protocol == "autonomous"
            else "# Single-Agent Literature Case Recall: C2-C10"
        ),
        "",
        "## Main result",
        "",
        (
            f"{result_sentence} Exact literature-operation recall passed for "
            f"{summary['operation_recall_pass_count']}/{len(reports)} cases. This is a "
            "descriptive result for one fixed benchmark run, not an estimate of general recall."
        ),
        "",
        "## Case results",
        "",
        "| Case | Pool (qualified) | Autonomous + fill | Exact recall | Pair direction | Pair P(improve/neutral/worsen) | objective_delta | Rank | Literature direction |",
        "|---|---:|---:|---|---|---|---:|---:|---|",
    ]
    for report in reports:
        pool = report["candidate_pool"]
        recall = report["case_recall"]
        probabilities = recall["pair_probabilities"]
        probability_text = (
            f"{probabilities['improve']:.4f}/{probabilities['neutral']:.4f}/{probabilities['worsen']:.4f}"
            if probabilities is not None
            else "-"
        )
        delta_text = (
            f"{recall['objective_delta']:.6f}"
            if recall["objective_delta"] is not None
            else "-"
        )
        rank_text = (
            f"{recall['global_objective_delta_rank']}/{pool['generated_count']}"
            if recall["global_objective_delta_rank"] is not None
            else "-"
        )
        lines.append(
            "| {case} | {count} ({qualified}) | {autonomous} + {fill} | {status} | "
            "{direction} | {probabilities} | {delta} | {rank} | {literature} ({match}) |".format(
                case=report["case"]["case_id"],
                count=pool["generated_count"],
                qualified=pool["qualified_count"],
                autonomous=pool["autonomous_candidate_count"],
                fill=pool["target_agnostic_fill_count"],
                status=recall["recall_status"],
                direction=recall["effect_direction"] or "-",
                probabilities=probability_text,
                delta=delta_text,
                rank=rank_text,
                literature=report["case"]["literature_effect_direction"],
                match=recall["literature_direction_status"],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                "The exact target operation was recalled for "
                + (", ".join(recalled) if recalled else "no case")
                + "."
            ),
            "",
            (
                "The recalled targets ranked "
                + (", ".join(str(rank) for rank in ranks) if ranks else "nowhere")
                + " by continuous objective_delta, respectively. Candidate recall and prioritization are separate outcomes."
            ),
            "",
            "## Protocol",
            "",
            "- Prepared Planner states contain the parent sequence, inherited parent chemistry, task direction, and the full executable modification space, but not the expected literature operation.",
            (
                "- Every candidate is produced by a Planner-selected GENERATE, REFINE, or DIVERSIFY action. The controller only caps the final batch at the remaining candidate count and stops at 100; deterministic fill is disabled."
                if protocol == "autonomous"
                else "- Each case uses up to 12 autonomous Planner steps. A target-agnostic completion phase may use the remaining budget up to 20 total iterations and 60 tool calls."
            ),
            "- Recall checks only exact normalized operation-set equality.",
            "- Qualification uses the Jiayifilter pair improve/neutral/worsen argmax with full probabilities. No objective_delta threshold is applied.",
            "- objective_delta is retained only as a continuous ranking score.",
            "- Frozen-model outputs are not experimental MIC, HC50, IC50, stability, or safety measurements.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _write_text_atomic(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(value)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m single_agent.case_recall")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    prepare.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    prepare.add_argument("--max-iterations", type=int, default=CASE_MAX_ITERATIONS)
    prepare.add_argument("--tool-call-budget", type=int, default=CASE_TOOL_CALL_BUDGET)
    fill = subparsers.add_parser("fill")
    fill.add_argument("state", type=Path)
    fill.add_argument("--output", required=True, type=Path)
    fill.add_argument("--target", type=int, default=100)
    fill.add_argument("--max-steps", type=int, default=4)
    report = subparsers.add_parser("report")
    report.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    report.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    report.add_argument("--fallback-output-root", type=Path)
    report.add_argument("--protocol", choices=("mixed", "autonomous"), default="mixed")
    report.add_argument("--allow-missing", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare_states(
                args.manifest,
                args.state_dir,
                max_iterations=args.max_iterations,
                tool_call_budget=args.tool_call_budget,
            )
        elif args.command == "fill":
            result = fill_candidate_pool(
                args.state,
                args.output,
                target_count=args.target,
                max_steps=args.max_steps,
            )
        else:
            result = build_reports(
                args.manifest,
                args.output_root,
                require_all_states=not args.allow_missing,
                fallback_output_root=args.fallback_output_root,
                protocol=args.protocol,
            )
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (AgentExecutorError, CaseRecallError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=__import__("sys").stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
