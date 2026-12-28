"""Run the fixed-proposal comparison between the full agent and a raw LLM."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from generation.combiner import (
    CombinationValidationError,
    candidate_id as generated_candidate_id,
    normalize_operations,
    operation_semantic_fingerprint,
)
from generation.modification_events import modification_event_from_operation
from generation.renderer import render_combined_display_sequence
from generation.validator import GenerationRuleValidator
from single_agent.case_recall import DEFAULT_MANIFEST, load_manifest, state_filename
from single_agent.executor import AgentExecutor
from single_agent.hybrid import HybridPlanner
from single_agent.model_client import (
    PlannerModelConfig,
    PlannerModelError,
    PlannerModelResult,
    create_planner_model_client,
    load_local_schema,
)
from single_agent.modification_space import expand_modification_terms, operation_to_edit
from single_agent.planner import (
    EditStrategy,
    HypothesisUpdate,
    HypothesisUpdateKind,
    PlannerAction,
    PlannerConfig,
    PlannerOutput,
    required_tool_requests,
)
from single_agent.policy import PolicyController
from single_agent.reasoner import LLMReasoner
from single_agent.state import (
    Candidate,
    CandidateStatus,
    ConstraintCheck,
    DesignState,
    Edit,
    StateStore,
)
from single_agent.tools import ToolContext
from single_agent.tools.amp import FullModificationScreeningTool
from smiles.compiler import CandidateStructureCompiler, StructureCompilationError


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "proposal_comparison_100_strict_slots"
OPERATION_SCHEMA = ROOT / "generation" / "schemas" / "operation.schema.json"
PROPOSAL_TARGET = 100
RECALL_CUTOFFS = (25, 50, 75, 100)
RAW_BATCH_SIZE = 20
RAW_BATCH_COUNT = PROPOSAL_TARGET // RAW_BATCH_SIZE
AGENT_MAX_ITERATIONS = 50
AGENT_TOOL_CALL_BUDGET = 150
EVALUATION_BATCH_SIZE = 20


class ProposalBenchmarkError(RuntimeError):
    """Raised when a proposal run cannot satisfy the frozen comparison protocol."""


class MeteredModelClient:
    """Persist model-call metadata without exposing credentials or prompt contents."""

    def __init__(self, client: Any, path: Path, *, purpose: str) -> None:
        self.client = client
        self.path = path
        self.purpose = purpose
        self.records = _read_json(path, default=[])
        if not isinstance(self.records, list):
            raise ProposalBenchmarkError(f"model call ledger is not an array: {path}")

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        schema_name: str,
    ) -> PlannerModelResult:
        record: dict[str, Any] = {
            "call_index": len(self.records) + 1,
            "purpose": self.purpose,
            "schema_name": schema_name,
        }
        try:
            result = self.client.complete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema=schema,
                schema_name=schema_name,
            )
        except Exception as exc:
            record.update(
                {
                    "status": "ERROR",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1000],
                }
            )
            self.records.append(record)
            _write_json_atomic(self.path, self.records)
            raise
        record.update(
            {
                "status": "SUCCESS",
                "response_id": result.response_id,
                "response_model": result.response_model,
                "usage": dict(result.usage) if result.usage is not None else None,
            }
        )
        self.records.append(record)
        _write_json_atomic(self.path, self.records)
        return result


def benchmark_cases() -> list[dict[str, Any]]:
    """Return C1-C10 while keeping expected operations out of every model prompt."""

    c1 = {
        "case_id": "C1",
        "parent_name": "Calcitermin",
        "modified_name": "Ac-Calcitermin",
        "parent_sequence": "VAIALKAAHYHTHKE",
        "parent_termini": "FREE_N_AND_C",
        "expected_operations": [{"type": "N_TERMINAL_ACETYLATION"}],
        "literature_effect_direction": None,
        "state": str(ROOT / "single_agent" / "examples" / "case1_calcitermin_state.json"),
    }
    remaining = []
    for case in load_manifest(DEFAULT_MANIFEST)["cases"]:
        item = dict(case)
        item["state"] = str(ROOT / "single_agent" / "examples" / state_filename(case))
        remaining.append(item)
    cases = [c1, *remaining]
    if [item["case_id"] for item in cases] != [f"C{index}" for index in range(1, 11)]:
        raise ProposalBenchmarkError("proposal benchmark must resolve C1-C10 in order")
    return cases


def run_agent_case(
    case: Mapping[str, Any],
    output_root: Path,
    model_config: PlannerModelConfig,
) -> dict[str, Any]:
    directory = _method_directory(output_root, str(case["case_id"]), "agent")
    result_path = directory / "result.json"
    completed = _completed_result(result_path)
    if completed is not None:
        return completed
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "state.json"
    if checkpoint.is_file():
        state = StateStore.load(checkpoint)
    else:
        source = StateStore.load(Path(str(case["state"])))
        state = DesignState.initial(
            source.task,
            max_iterations=AGENT_MAX_ITERATIONS,
            tool_call_budget=AGENT_TOOL_CALL_BUDGET,
        )
        StateStore.save(checkpoint, state)

    metered = MeteredModelClient(
        create_planner_model_client(model_config),
        directory / "model-calls.json",
        purpose="agent_planner",
    )
    planner_config = PlannerConfig(
        diversity_threshold=0.30,
        max_uncertainty=1.0,
        stagnation_limit=8,
        generate_budget=RAW_BATCH_SIZE,
        refine_budget=RAW_BATCH_SIZE,
        diversify_budget=RAW_BATCH_SIZE,
    )
    planner = HybridPlanner(
        LLMReasoner(metered),
        policy_controller=PolicyController(planner_config),
    )
    executor = AgentExecutor()
    proposal_slots = _agent_proposal_slot_count(state)
    while (
        proposal_slots < PROPOSAL_TARGET
        and state.search.budget.remaining_iterations > 0
    ):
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
    result = _build_method_result(
        case,
        method="agent",
        proposals=proposals,
        candidates=state.candidates.candidates,
        evaluations=_agent_evaluations(state.candidates.candidates),
        model_records=metered.records,
        tool_call_count=len(state.memory.tool_history),
        extra={
            "state": str(checkpoint),
            "state_fingerprint": state.fingerprint(),
            "planner_iterations": state.search.iteration,
            "planner_safety_limit": AGENT_MAX_ITERATIONS,
            "tool_call_safety_limit": AGENT_TOOL_CALL_BUDGET,
            "proposal_accounting": "REQUESTED_GENERATION_SLOTS",
        },
    )
    _write_json_atomic(result_path, result)
    return result


def run_raw_case(
    case: Mapping[str, Any],
    output_root: Path,
    model_config: PlannerModelConfig,
) -> dict[str, Any]:
    directory = _method_directory(output_root, str(case["case_id"]), "raw_llm")
    result_path = directory / "result.json"
    completed = _completed_result(result_path)
    if completed is not None:
        return completed
    directory.mkdir(parents=True, exist_ok=True)
    state = StateStore.load(Path(str(case["state"])))
    progress_path = directory / "proposal-progress.json"
    progress = _read_json(
        progress_path,
        default={
            "protocol": "FIVE_INDEPENDENT_BATCHES_WITHOUT_FEEDBACK",
            "completed_batches": 0,
            "proposals": [],
        },
    )
    if not isinstance(progress, dict) or not isinstance(progress.get("proposals"), list):
        raise ProposalBenchmarkError(f"invalid raw LLM progress file: {progress_path}")
    metered = MeteredModelClient(
        create_planner_model_client(model_config),
        directory / "model-calls.json",
        purpose="raw_llm_candidate_generation",
    )
    schema = _raw_response_schema(state.task.hard_constraints.max_edits)
    start_batch = int(progress.get("completed_batches", 0))
    for batch_index in range(start_batch, RAW_BATCH_COUNT):
        payload = _request_raw_batch(
            metered,
            state,
            schema,
            batch_index=batch_index,
        )
        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list) or len(raw_candidates) != RAW_BATCH_SIZE:
            raise ProposalBenchmarkError(
                f"raw LLM batch {batch_index + 1} returned "
                f"{len(raw_candidates) if isinstance(raw_candidates, list) else 'non-array'} "
                f"candidates; expected {RAW_BATCH_SIZE}"
            )
        seen = {
            str(item["operation_signature"])
            for item in progress["proposals"]
            if item.get("operation_signature") is not None
        }
        for raw in raw_candidates:
            proposal = _validate_raw_proposal(
                state,
                raw,
                proposal_index=len(progress["proposals"]) + 1,
                batch_index=batch_index + 1,
                seen_signatures=seen,
            )
            progress["proposals"].append(proposal)
            if proposal.get("operation_signature") is not None:
                seen.add(str(proposal["operation_signature"]))
        progress["completed_batches"] = batch_index + 1
        _write_json_atomic(progress_path, progress)

    proposals = list(progress["proposals"])
    if len(proposals) != PROPOSAL_TARGET:
        raise ProposalBenchmarkError(
            f"raw LLM produced {len(proposals)}/{PROPOSAL_TARGET} proposals"
        )
    candidates = _raw_unique_candidates(state, proposals)
    evaluations, evaluation_calls = _evaluate_raw_candidates(
        state,
        candidates,
        directory / "evaluations.json",
    )
    result = _build_method_result(
        case,
        method="raw_llm",
        proposals=proposals,
        candidates=candidates,
        evaluations=evaluations,
        model_records=metered.records,
        tool_call_count=evaluation_calls,
        extra={
            "batch_size": RAW_BATCH_SIZE,
            "batch_count": RAW_BATCH_COUNT,
            "batch_feedback": False,
            "progress": str(progress_path),
        },
    )
    _write_json_atomic(result_path, result)
    return result


def _request_raw_batch(
    client: MeteredModelClient,
    state: DesignState,
    schema: dict[str, Any],
    *,
    batch_index: int,
) -> Mapping[str, Any]:
    prompt = json.dumps(
        {
            "task": state.task.to_dict(),
            "batch_index": batch_index + 1,
            "batch_count": RAW_BATCH_COUNT,
            "candidate_count": RAW_BATCH_SIZE,
            "instruction": (
                "Propose exactly 20 scientifically promising and internally diverse AMP "
                "modification candidates. Each candidate is relative to the declared parent "
                "chemistry and may contain at most hard_constraints.max_edits operations. "
                "Positions are one-based. This batch is independent: you have no earlier "
                "candidates, validator results, model scores, or tool feedback. Do not invent "
                "measurements and return only the schema fields."
            ),
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    last_error: Exception | None = None
    for _ in range(2):
        try:
            result = client.complete_json(
                system_prompt=(
                    "You are an unassisted language model proposing chemical modifications "
                    "for an antimicrobial peptide. You have no tools, persistent state, "
                    "retrieval, validation feedback, or candidate-scoring feedback. Follow "
                    "the supplied operation schema and task constraints."
                ),
                user_prompt=prompt,
                schema=schema,
                schema_name="raw_llm_amp_proposals",
            )
            return result.payload
        except (PlannerModelError, ValueError, TypeError) as exc:
            last_error = exc
    raise ProposalBenchmarkError(
        f"raw LLM batch {batch_index + 1} failed after two no-feedback retries: {last_error}"
    )


def _raw_response_schema(max_edits: int) -> dict[str, Any]:
    operation = load_local_schema(OPERATION_SCHEMA)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["candidates"],
        "properties": {
            "candidates": {
                "type": "array",
                "minItems": RAW_BATCH_SIZE,
                "maxItems": RAW_BATCH_SIZE,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["operations"],
                    "properties": {
                        "operations": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": max_edits,
                            "items": operation,
                        }
                    },
                },
            }
        },
    }


def _validate_raw_proposal(
    state: DesignState,
    raw: Any,
    *,
    proposal_index: int,
    batch_index: int,
    seen_signatures: set[str],
) -> dict[str, Any]:
    operations = raw.get("operations") if isinstance(raw, Mapping) else None
    record: dict[str, Any] = {
        "proposal_index": proposal_index,
        "batch_index": batch_index,
        "raw_operations": operations,
        "normalized_operations": None,
        "operation_signature": None,
        "candidate_id": None,
        "status": "INVALID",
        "error": None,
    }
    if not isinstance(operations, list) or not operations:
        record["error"] = "operations must be a non-empty array"
        return record
    try:
        candidate = _candidate_from_operations(state, operations, hypothesis_id="RAW_LLM")
    except (CombinationValidationError, StructureCompilationError, KeyError, TypeError, ValueError) as exc:
        record["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        return record
    signature = operation_semantic_fingerprint(candidate.operations)
    record.update(
        {
            "normalized_operations": [dict(item) for item in candidate.operations],
            "operation_signature": signature,
            "candidate_id": candidate.id,
            "status": "VALID_DUPLICATE" if signature in seen_signatures else "VALID_UNIQUE",
        }
    )
    return record


def _candidate_from_operations(
    state: DesignState,
    operations: Sequence[Mapping[str, Any]],
    *,
    hypothesis_id: str,
) -> Candidate:
    normalized = normalize_operations(
        GenerationRuleValidator(),
        state.task.source_sequence,
        [dict(item) for item in operations],
        min_operations=1,
        max_operations=state.task.hard_constraints.max_edits,
    )
    allowed = set(expand_modification_terms(state.task.hard_constraints.allowed_edit_types))
    disallowed = sorted({str(item["type"]) for item in normalized} - allowed)
    if disallowed:
        raise ValueError(f"disallowed operation types: {disallowed}")
    compiler = CandidateStructureCompiler()
    parent_key = None
    parent_context = state.task.parent_chemical_context
    if parent_context is not None:
        declared, _ = compiler.validate_parent_chemical_context(
            state.task.source_sequence,
            parent_context.to_dict(),
        )
        parent_key = declared.structure_key
        compiler.compile_with_parent_context(
            state.task.source_sequence,
            normalized,
            parent_context.to_dict(),
        )
    identity: Any = normalized[0] if len(normalized) == 1 else normalized
    return Candidate(
        id=generated_candidate_id(
            state.task.source_sequence,
            identity,
            parent_structure_key=parent_key,
        ),
        sequence=CandidateStructureCompiler.substituted_sequence(
            state.task.source_sequence, normalized
        ),
        parent=state.task.source_sequence,
        edits=tuple(
            Edit.from_dict(operation_to_edit(item, len(state.task.source_sequence)))
            for item in normalized
        ),
        hypothesis_id=hypothesis_id,
        rationale="Raw LLM proposal without tools or iterative feedback.",
        constraint_check=ConstraintCheck(passed=True),
        tool_predictions={
            "generator": "raw_llm_no_tools_v1",
            "display_sequence": render_combined_display_sequence(
                state.task.source_sequence, normalized
            ),
            "modification_events": [
                modification_event_from_operation(item) for item in normalized
            ],
        },
        external_evaluation=None,
        objective_delta=None,
        edit_distance=len(normalized),
        status=CandidateStatus.GENERATED,
        operations=tuple(normalized),
    )


def _raw_unique_candidates(
    state: DesignState, proposals: Sequence[Mapping[str, Any]]
) -> tuple[Candidate, ...]:
    candidates: list[Candidate] = []
    seen: set[str] = set()
    for proposal in proposals:
        signature = proposal.get("operation_signature")
        operations = proposal.get("normalized_operations")
        if signature is None or signature in seen or not isinstance(operations, list):
            continue
        candidates.append(_candidate_from_operations(state, operations, hypothesis_id="RAW_LLM"))
        seen.add(str(signature))
    return tuple(candidates)


def _evaluate_raw_candidates(
    state: DesignState,
    candidates: Sequence[Candidate],
    path: Path,
) -> tuple[dict[str, dict[str, Any]], int]:
    stored = _read_json(path, default={"evaluations": {}, "tool_call_count": 0})
    if not isinstance(stored, dict) or not isinstance(stored.get("evaluations"), dict):
        raise ProposalBenchmarkError(f"invalid raw evaluation checkpoint: {path}")
    evaluations = dict(stored["evaluations"])
    tool_calls = int(stored.get("tool_call_count", 0))
    pending = [candidate for candidate in candidates if candidate.id not in evaluations]
    if pending:
        tool = FullModificationScreeningTool()
        decision = _evaluation_decision(state)
        for start in range(0, len(pending), EVALUATION_BATCH_SIZE):
            batch = tuple(pending[start : start + EVALUATION_BATCH_SIZE])
            result = tool.run(ToolContext(state, decision, None, batch))
            values = result.payload.get("evaluations")
            if not isinstance(values, list):
                raise ProposalBenchmarkError("Jiayifilter returned no raw-baseline evaluations")
            for value in values:
                evaluations[str(value["candidate_id"])] = dict(value)
            tool_calls += 1
            _write_json_atomic(
                path,
                {"evaluations": evaluations, "tool_call_count": tool_calls},
            )
    return evaluations, tool_calls


def _evaluation_decision(state: DesignState) -> PlannerOutput:
    return PlannerOutput(
        action=PlannerAction.VERIFY,
        diagnosis="Apply the common frozen evaluator after proposal generation.",
        reason="Post-hoc evaluation is shared by both comparison methods.",
        active_hypothesis_id=None,
        new_hypothesis=None,
        information_need=(),
        tools_to_call=required_tool_requests(PlannerAction.VERIFY),
        hypothesis_update=HypothesisUpdate(
            kind=HypothesisUpdateKind.NONE,
            hypothesis_id=None,
            rationale="Post-hoc evaluation does not alter a search hypothesis.",
        ),
        edit_strategy=EditStrategy(
            edit_types=state.task.hard_constraints.allowed_edit_types,
            property_direction={
                state.task.objective.property: state.task.objective.direction.value
            },
        ),
        generation_budget=0,
        selection_policy=PolicyController().evaluate(state).selection_policy,
    )


def _agent_proposals(state: DesignState) -> list[dict[str, Any]]:
    final = {candidate.id: candidate for candidate in state.candidates.candidates}
    proposals: list[dict[str, Any]] = []
    seen: set[str] = set()
    for observation in state.memory.tool_history:
        if observation.tool != "generate_candidates":
            continue
        values = observation.result.get("candidates")
        if not isinstance(values, list):
            continue
        requested_slots = observation.query.get("generation_budget")
        if not isinstance(requested_slots, int) or requested_slots < len(values):
            raise ProposalBenchmarkError(
                "agent generation history has an invalid generation_budget"
            )
        for raw in values:
            candidate = Candidate.from_dict(raw)
            current = final.get(candidate.id, candidate)
            signature = operation_semantic_fingerprint(current.operations)
            valid = current.constraint_check.passed
            status = (
                "INVALID"
                if not valid
                else "VALID_DUPLICATE"
                if signature in seen
                else "VALID_UNIQUE"
            )
            proposals.append(
                {
                    "proposal_index": len(proposals) + 1,
                    "planner_iteration": observation.round,
                    "raw_operations": [dict(item) for item in candidate.operations],
                    "normalized_operations": [dict(item) for item in current.operations],
                    "operation_signature": signature,
                    "candidate_id": current.id,
                    "status": status,
                    "error": None if valid else list(current.constraint_check.violations),
                }
            )
            if valid:
                seen.add(signature)
        for _ in range(requested_slots - len(values)):
            proposals.append(
                {
                    "proposal_index": len(proposals) + 1,
                    "planner_iteration": observation.round,
                    "raw_operations": None,
                    "normalized_operations": None,
                    "operation_signature": None,
                    "candidate_id": None,
                    "status": "NO_CANDIDATE",
                    "error": "GENERATION_SLOT_UNFILLED",
                }
            )
    return proposals


def _agent_proposal_slot_count(state: DesignState) -> int:
    total = 0
    for observation in state.memory.tool_history:
        if observation.tool != "generate_candidates":
            continue
        budget = observation.query.get("generation_budget")
        if not isinstance(budget, int) or budget < 1:
            raise ProposalBenchmarkError(
                "agent generation history is missing a positive generation_budget"
            )
        total += budget
    return total


def _agent_evaluations(candidates: Sequence[Candidate]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if candidate.external_evaluation is None:
            continue
        screening = candidate.tool_predictions.get("screening")
        value = dict(screening) if isinstance(screening, Mapping) else {}
        value.update(
            {
                "candidate_id": candidate.id,
                "target_score": candidate.external_evaluation.target_score,
                "objective_delta": candidate.objective_delta,
                "secondary_scores": dict(candidate.external_evaluation.secondary_scores),
                "uncertainty": candidate.external_evaluation.uncertainty,
                "qualified": candidate.external_evaluation.qualified,
            }
        )
        output[candidate.id] = value
    return output


def _build_method_result(
    case: Mapping[str, Any],
    *,
    method: str,
    proposals: Sequence[Mapping[str, Any]],
    candidates: Sequence[Candidate],
    evaluations: Mapping[str, Mapping[str, Any]],
    model_records: Sequence[Mapping[str, Any]],
    tool_call_count: int,
    extra: Mapping[str, Any],
) -> dict[str, Any]:
    expected = normalize_operations(
        GenerationRuleValidator(),
        str(case["parent_sequence"]),
        [dict(item) for item in case["expected_operations"]],
        min_operations=1,
        max_operations=len(case["expected_operations"]),
    )
    target_signature = operation_semantic_fingerprint(expected)
    target_proposals = [
        item
        for item in proposals
        if item.get("operation_signature") == target_signature
    ]
    first_target = target_proposals[0] if target_proposals else None
    first_index = int(first_target["proposal_index"]) if first_target is not None else None
    by_signature = {
        operation_semantic_fingerprint(candidate.operations): candidate
        for candidate in candidates
    }
    target_candidate = by_signature.get(target_signature)
    target_evaluation = (
        evaluations.get(target_candidate.id) if target_candidate is not None else None
    )
    ranked = sorted(
        evaluations.values(),
        key=lambda item: (-float(item["objective_delta"]), str(item["candidate_id"])),
    )
    target_rank = (
        next(
            (
                index
                for index, item in enumerate(ranked, start=1)
                if target_candidate is not None and item["candidate_id"] == target_candidate.id
            ),
            None,
        )
        if target_evaluation is not None
        else None
    )
    valid = [item for item in proposals if str(item.get("status", "")).startswith("VALID_")]
    unique = [item for item in proposals if item.get("status") == "VALID_UNIQUE"]
    duplicates = [item for item in proposals if item.get("status") == "VALID_DUPLICATE"]
    invalid = [item for item in proposals if item.get("status") == "INVALID"]
    unfilled = [item for item in proposals if item.get("status") == "NO_CANDIDATE"]
    pair = target_evaluation.get("secondary_scores", {}) if target_evaluation else {}
    return {
        "status": "COMPLETED" if len(proposals) == PROPOSAL_TARGET else "INCOMPLETE",
        "method": method,
        "model": _model_summary(model_records),
        "case": {
            "case_id": case["case_id"],
            "parent_name": case["parent_name"],
            "parent_sequence": case["parent_sequence"],
            "expected_operations": expected,
        },
        "proposal_budget": PROPOSAL_TARGET,
        "proposal_count": len(proposals),
        "valid_proposal_count": len(valid),
        "unique_valid_candidate_count": len(unique),
        "duplicate_proposal_count": len(duplicates),
        "invalid_proposal_count": len(invalid),
        "unfilled_proposal_count": len(unfilled),
        "valid_rate": len(valid) / len(proposals) if proposals else 0.0,
        "unique_yield": len(unique) / len(proposals) if proposals else 0.0,
        "recall": {
            f"recall_at_{cutoff}": bool(first_index is not None and first_index <= cutoff)
            for cutoff in RECALL_CUTOFFS
        },
        "target": {
            "first_proposal_index": first_index,
            "proposal_occurrence_count": len(target_proposals),
            "candidate_id": target_candidate.id if target_candidate is not None else None,
            "effect_direction": (
                target_evaluation.get("effect_direction") if target_evaluation else None
            ),
            "pair_probabilities": (
                {
                    direction: pair.get(f"pair_{direction}_probability")
                    for direction in ("improve", "neutral", "worsen")
                }
                if target_evaluation
                else None
            ),
            "objective_delta": (
                target_evaluation.get("objective_delta") if target_evaluation else None
            ),
            "objective_delta_rank": target_rank,
            "qualified": target_evaluation.get("qualified") if target_evaluation else None,
        },
        "resource_usage": {
            "model_call_count": len(model_records),
            "successful_model_call_count": sum(
                item.get("status") == "SUCCESS" for item in model_records
            ),
            "tool_call_count": tool_call_count,
            "tokens": _aggregate_usage(model_records),
        },
        "proposals": list(proposals),
        "extra": dict(extra),
    }


def build_summary(output_root: Path, *, require_all: bool = True) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    missing: list[str] = []
    for case in benchmark_cases():
        for method in ("agent", "raw_llm"):
            path = _method_directory(output_root, str(case["case_id"]), method) / "result.json"
            value = _completed_result(path)
            if value is None:
                missing.append(f"{case['case_id']}:{method}")
            else:
                results.append(value)
    if missing and require_all:
        raise ProposalBenchmarkError(f"missing completed runs: {missing}")
    summary = {
        "benchmark_id": "agent_vs_raw_llm_fixed_100_proposal_slots_v2",
        "proposal_budget_per_case_method": PROPOSAL_TARGET,
        "repeat_count": 1,
        "case_count": 10,
        "missing_runs": missing,
        "methods": {
            method: _aggregate_method(results, method)
            for method in ("agent", "raw_llm")
        },
        "cases": [
            {
                "case_id": result["case"]["case_id"],
                "method": result["method"],
                "proposal_count": result["proposal_count"],
                "valid_proposal_count": result["valid_proposal_count"],
                "unique_valid_candidate_count": result["unique_valid_candidate_count"],
                "unfilled_proposal_count": result["unfilled_proposal_count"],
                "recall": result["recall"],
                "target_first_proposal_index": result["target"]["first_proposal_index"],
                "model_call_count": result["resource_usage"]["model_call_count"],
                "tool_call_count": result["resource_usage"]["tool_call_count"],
            }
            for result in results
        ],
    }
    _write_json_atomic(output_root / "summary.json", summary)
    _write_text_atomic(output_root / "REPORT.md", _markdown_report(summary))
    return summary


def _aggregate_method(results: Sequence[Mapping[str, Any]], method: str) -> dict[str, Any]:
    selected = [item for item in results if item["method"] == method]
    return {
        "completed_case_count": len(selected),
        "recall": {
            f"recall_at_{cutoff}": sum(
                bool(item["recall"][f"recall_at_{cutoff}"]) for item in selected
            )
            for cutoff in RECALL_CUTOFFS
        },
        "valid_proposal_count": sum(int(item["valid_proposal_count"]) for item in selected),
        "unique_valid_candidate_count": sum(
            int(item["unique_valid_candidate_count"]) for item in selected
        ),
        "duplicate_proposal_count": sum(
            int(item["duplicate_proposal_count"]) for item in selected
        ),
        "invalid_proposal_count": sum(int(item["invalid_proposal_count"]) for item in selected),
        "unfilled_proposal_count": sum(
            int(item["unfilled_proposal_count"]) for item in selected
        ),
        "model_call_count": sum(
            int(item["resource_usage"]["model_call_count"]) for item in selected
        ),
        "tool_call_count": sum(
            int(item["resource_usage"]["tool_call_count"]) for item in selected
        ),
    }


def _markdown_report(summary: Mapping[str, Any]) -> str:
    methods = summary["methods"]
    lines = [
        "# Agent vs Raw LLM: Fixed 100-Proposal Comparison",
        "",
        "## Main result",
        "",
        "This quick validation uses one run per case and method. Every emitted candidate consumes one of 100 proposal slots; duplicate and invalid raw-LLM outputs are not replaced.",
        "",
        "| Method | Completed cases | Recall@25 | Recall@50 | Recall@75 | Recall@100 | Valid proposals | Unique valid | Invalid | Duplicate | Unfilled | Model calls | Tool calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("agent", "raw_llm"):
        item = methods[method]
        recall = item["recall"]
        lines.append(
            "| {method} | {cases} | {r25} | {r50} | {r75} | {r100} | {valid} | {unique} | {invalid} | {duplicate} | {unfilled} | {models} | {tools} |".format(
                method=method,
                cases=item["completed_case_count"],
                r25=recall["recall_at_25"],
                r50=recall["recall_at_50"],
                r75=recall["recall_at_75"],
                r100=recall["recall_at_100"],
                valid=item["valid_proposal_count"],
                unique=item["unique_valid_candidate_count"],
                invalid=item["invalid_proposal_count"],
                duplicate=item["duplicate_proposal_count"],
                unfilled=item["unfilled_proposal_count"],
                models=item["model_call_count"],
                tools=item["tool_call_count"],
            )
        )
    lines.extend(
        [
            "",
            "## Case-level recall",
            "",
            "| Case | Method | Valid/100 | Unique/100 | First target proposal | R@25 | R@50 | R@75 | R@100 |",
            "|---|---|---:|---:|---:|---|---|---|---|",
        ]
    )
    for item in summary["cases"]:
        recall = item["recall"]
        lines.append(
            "| {case} | {method} | {valid} | {unique} | {first} | {r25} | {r50} | {r75} | {r100} |".format(
                case=item["case_id"],
                method=item["method"],
                valid=item["valid_proposal_count"],
                unique=item["unique_valid_candidate_count"],
                first=item["target_first_proposal_index"] or "-",
                r25="PASS" if recall["recall_at_25"] else "FAIL",
                r50="PASS" if recall["recall_at_50"] else "FAIL",
                r75="PASS" if recall["recall_at_75"] else "FAIL",
                r100="PASS" if recall["recall_at_100"] else "FAIL",
            )
        )
    lines.extend(
        [
            "",
            "## Protocol",
            "",
            "- Both methods use the same configured base model and the same answer-isolated case task.",
            "- The full agent may plan, retrieve evidence, validate chemistry, and use Jiayifilter feedback adaptively. A generation action consumes its full requested generation_budget; any unreturned slots are recorded as NO_CANDIDATE and cannot be retried.",
            "- The raw LLM emits five independent batches of 20 structured candidates. No earlier candidate, validation result, or Jiayifilter result is included in a later prompt.",
            "- Jiayifilter pair argmax determines effect direction; objective_delta remains a continuous post-hoc ranking score.",
            "- One run is descriptive quick validation and does not estimate stochastic variance.",
            "",
        ]
    )
    return "\n".join(lines)


def _model_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    models = sorted(
        {
            str(item["response_model"])
            for item in records
            if item.get("response_model") is not None
        }
    )
    return {"response_models": models}


def _aggregate_usage(records: Sequence[Mapping[str, Any]]) -> dict[str, int | None]:
    aliases = {
        "input_tokens": ("input_tokens", "prompt_tokens"),
        "output_tokens": ("output_tokens", "completion_tokens"),
        "total_tokens": ("total_tokens",),
    }
    output: dict[str, int | None] = {}
    for label, keys in aliases.items():
        values: list[int] = []
        for record in records:
            usage = record.get("usage")
            if not isinstance(usage, Mapping):
                continue
            value = next((usage[key] for key in keys if isinstance(usage.get(key), int)), None)
            if value is not None:
                values.append(int(value))
        output[label] = sum(values) if values else None
    return output


def _completed_result(path: Path) -> dict[str, Any] | None:
    value = _read_json(path, default=None)
    if (
        isinstance(value, dict)
        and value.get("status") == "COMPLETED"
        and value.get("proposal_count") == PROPOSAL_TARGET
    ):
        return value
    return None


def _method_directory(output_root: Path, case_id: str, method: str) -> Path:
    return output_root / "cases" / case_id / method


def _read_json(path: Path, *, default: Any) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, value: Any) -> None:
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
    parser = argparse.ArgumentParser(prog="python -m single_agent.proposal_benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    run.add_argument("--method", choices=("agent", "raw_llm", "both"), default="both")
    run.add_argument("--case", dest="case_ids", action="append")
    report = subparsers.add_parser("report")
    report.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    report.add_argument("--allow-missing", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "report":
            result = build_summary(args.output_root, require_all=not args.allow_missing)
        else:
            selected = set(args.case_ids or [f"C{index}" for index in range(1, 11)])
            unknown = sorted(selected - {f"C{index}" for index in range(1, 11)})
            if unknown:
                raise ProposalBenchmarkError(f"unknown cases: {unknown}")
            model_config = PlannerModelConfig.from_env()
            completed: list[dict[str, Any]] = []
            methods = ("agent", "raw_llm") if args.method == "both" else (args.method,)
            for case in benchmark_cases():
                if case["case_id"] not in selected:
                    continue
                for method in methods:
                    completed.append(
                        run_agent_case(case, args.output_root, model_config)
                        if method == "agent"
                        else run_raw_case(case, args.output_root, model_config)
                    )
            result = {
                "completed": [
                    {
                        "case_id": item["case"]["case_id"],
                        "method": item["method"],
                        "proposal_count": item["proposal_count"],
                        "recall_at_100": item["recall"]["recall_at_100"],
                    }
                    for item in completed
                ]
            }
            if len(selected) == 10 and args.method == "both":
                result["summary"] = build_summary(args.output_root)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (OSError, ProposalBenchmarkError, ValueError) as exc:
        print(f"error: {exc}", file=__import__("sys").stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
