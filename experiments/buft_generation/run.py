"""Run the five BUFT proposal methods and score their frozen candidate pools."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.aurein_generation.comparisons import _pad_proposals, _unique_candidates
from experiments.buft_generation.protocol import (
    METHODS, ROOT, SEEDS, SINGLE_EDIT_SLOTS, SLOTS,
    configured_model, knowledge_provider, preflight, verify,
)
from experiments.extra11.run import LockedScreeningBackend, digest, failure_type, next_parallelism, now, read_json
from single_agent.ablation_benchmark import NoEvaluatorPolicyController, NoEvaluatorReasoner, NoEvaluatorScreeningTool
from single_agent.dynamic_budget import DynamicBudgetConfig
from single_agent.exp5_baselines import make_proposals, random_operations, retrieval_operations
from single_agent.exp6_benchmark import AuditedHybridPlanner
from single_agent.exp6_pilot import AuditedPlannerClient, write_json
from single_agent.executor import AgentExecutor
from single_agent.model_client import create_planner_model_client
from single_agent.planner import PlannerAction, PlannerConfig
from single_agent.policy import PolicyController
from single_agent.proposal_benchmark import (
    MeteredModelClient, RAW_BATCH_COUNT, RAW_BATCH_SIZE, _agent_evaluations, _agent_proposal_slot_count, _agent_proposals,
    _evaluation_decision, _raw_response_schema, _raw_unique_candidates, _request_raw_batch, _validate_raw_proposal,
)
from single_agent.reasoner import LLMReasoner, LLMReasonerConfig
from single_agent.state import StateStore
from single_agent.tools import AmpToolRegistry, ToolContext
from single_agent.tools.amp import (
    CandidateGenerationTool, ConstraintCheckingTool, FullModificationScreeningTool,
    MatchedPairKnowledgeTool, SequenceAnalysisTool, build_amp_tool_registry,
)

AGENT_METHODS = ("feedback", "no_evaluator")
JOBS = tuple((method, seed) for method in METHODS for seed in SEEDS)
GENERATING = {PlannerAction.GENERATE, PlannerAction.REFINE, PlannerAction.DIVERSIFY}
SCORE_BATCH = 20


def _directory(output: Path, job: tuple[str, int]) -> Path:
    method, seed = job
    return output / method / f"seed{seed}"


def _model_config(seed: int):
    return replace(configured_model(), seed=seed, temperature=1.0, top_p=1.0, timeout_seconds=300)


def _client(directory: Path, seed: int) -> AuditedPlannerClient:
    path = directory / "model-calls.json"
    client = AuditedPlannerClient(_model_config(seed), path, recover_json_preamble=True,
                                  http_retry_limit=0, timeout_retry_limit=1)
    client.records = read_json(path, [])
    return client


def _search_agent(output: Path, directory: Path, method: str, seed: int, device: str) -> dict:
    checkpoint = directory / "state.json"
    state = StateStore.load(checkpoint if checkpoint.exists() else output / "initial-state.json")
    StateStore.save(checkpoint, state)
    client = _client(directory, seed)
    reasoner_config = LLMReasonerConfig(max_attempts=3, schema_hint=True, policy_hint=True, parsimony_prompt=True)
    planner_config = PlannerConfig(
        max_uncertainty=1.0, stagnation_limit=50, generate_budget=20, refine_budget=15, diversify_budget=20,
        parsimony_mode=True, single_edit_min_slots=SINGLE_EDIT_SLOTS,
        edit_complexity_penalty=0.08, refine_min_delta=0.05,
    )
    budget_config = DynamicBudgetConfig(
        parsimony_mode=True, single_edit_min_slots=SINGLE_EDIT_SLOTS, edit_complexity_penalty=0.08,
    )
    provider = knowledge_provider(output)
    if method == "no_evaluator":
        reasoner = NoEvaluatorReasoner(client, config=reasoner_config, unrestricted_actions=True)
        policy = NoEvaluatorPolicyController(planner_config, unrestricted_actions=True)
        tools = AmpToolRegistry((
            SequenceAnalysisTool(), MatchedPairKnowledgeTool(provider=provider),
            CandidateGenerationTool(budget_config=budget_config), ConstraintCheckingTool(), NoEvaluatorScreeningTool(),
        ))
    else:
        reasoner = LLMReasoner(client, config=reasoner_config)
        policy = PolicyController(planner_config)
        tools = build_amp_tool_registry(
            screening_backend=LockedScreeningBackend(output, device), knowledge_provider=provider, budget_config=budget_config,
        )
    planner = AuditedHybridPlanner(reasoner, policy_controller=policy)
    executor = AgentExecutor(tool_registry=tools)
    stop = "ITERATION_BUDGET"
    slots = _agent_proposal_slot_count(state)
    terminal_checkpoint = bool(
        state.memory.decision_history and state.memory.decision_history[-1]["action"] == PlannerAction.STOP.value
    )
    while not terminal_checkpoint and slots < SLOTS and state.search.budget.remaining_iterations > 0:
        decision = planner.plan(state)
        if decision.action in GENERATING:
            decision = replace(decision, generation_budget=min(decision.generation_budget, SLOTS - slots))
        if len(decision.tools_to_call) > state.search.budget.tool_calls_remaining:
            stop = "TOOL_CALL_BUDGET"
            break
        execution = executor.execute(state, decision, checkpoint_path=checkpoint)
        state = execution.state
        slots = _agent_proposal_slot_count(state)
        write_json(directory / "progress.json", {
            "iteration": state.search.iteration, "proposal_slots": slots,
            "unique_valid": sum(c.constraint_check.passed for c in state.candidates.candidates),
            "model_calls": len(client.records), "updated_at": now(),
        })
        terminal_checkpoint = execution.terminal
    if slots >= SLOTS:
        stop = "PROPOSAL_BUDGET"
    elif terminal_checkpoint:
        stop = "POLICY_STOP"
    candidates = _unique_candidates(state.candidates.candidates)
    scores = _agent_evaluations(candidates)
    if method == "no_evaluator" and scores:
        raise ValueError("No-evaluator search retained scores")
    if method == "feedback":
        if set(scores) != {candidate.id for candidate in candidates}:
            raise ValueError("Feedback search failed to evaluate some valid candidates")
        write_json(directory / "evaluations.json", {
            "evaluations": scores, "tool_call_count": 0, "evaluation_timing": "in_loop",
        })
    tool_calls = len(state.memory.tool_history)
    suppressed = sum(item.tool == "evaluate_candidates" for item in state.memory.tool_history) if method == "no_evaluator" else 0
    return {
        "proposals": _pad_proposals(_agent_proposals(state)),
        "consumed_slots": slots, "stop_reason": stop, "iterations": state.search.iteration,
        "model_calls": len(client.records), "search_tool_calls": tool_calls - suppressed,
        "suppressed_evaluator_calls": suppressed,
    }


def _search_raw(directory: Path, state, seed: int) -> dict:
    path = directory / "proposal-progress.json"
    progress = read_json(path, {"completed_batches": 0, "proposals": [], "state_fingerprint": state.fingerprint()})
    if progress["state_fingerprint"] != state.fingerprint():
        raise ValueError("Raw-LLM checkpoint has a different parent task")
    client = MeteredModelClient(create_planner_model_client(_model_config(seed)), directory / "model-calls.json",
                                purpose="buft_raw_llm_proposals")
    schema = _raw_response_schema(state.task.hard_constraints.max_edits)
    proposals = progress["proposals"]
    seen = {item["operation_signature"] for item in proposals if item["operation_signature"]}
    for batch in range(progress["completed_batches"], RAW_BATCH_COUNT):
        payload = _request_raw_batch(client, state, schema, batch_index=batch)
        raw = payload.get("candidates")
        if not isinstance(raw, list) or len(raw) != RAW_BATCH_SIZE:
            raise ValueError(f"Raw-LLM batch {batch + 1} must return {RAW_BATCH_SIZE} proposals")
        for item in raw:
            proposal = _validate_raw_proposal(
                state, item, proposal_index=len(proposals) + 1, batch_index=batch + 1, seen_signatures=seen,
            )
            proposals.append(proposal)
            if proposal["operation_signature"]:
                seen.add(proposal["operation_signature"])
        progress["completed_batches"] = batch + 1
        write_json(path, progress)
    return {
        "proposals": _pad_proposals(proposals), "model_calls": len(client.records),
        "consumed_slots": len(proposals), "stop_reason": "100_FIXED_SLOTS", "search_tool_calls": 0,
    }


def _search_fixed(output: Path, directory: Path, method: str, seed: int) -> dict:
    state = StateStore.load(output / "initial-state.json")
    if method == "raw_llm":
        return _search_raw(directory, state, seed)
    metadata = {}
    if method == "retrieval_only":
        operations, metadata = retrieval_operations(state, provider=knowledge_provider(output))
    else:
        operations = random_operations(state, seed)
    proposals, _ = make_proposals(state, operations, method)
    return {
        "proposals": _pad_proposals(proposals), "consumed_slots": SLOTS, "stop_reason": "100_FIXED_SLOTS",
        "model_calls": 0, "search_tool_calls": metadata.get("retrieval_tool_calls", 0),
        "retrieval": metadata or None,
    }


def verify_search_lock(output: Path) -> dict:
    lock = read_json(output / "SEARCH_LOCK.json")
    if lock["protocol_sha256"] != digest(output / "protocol.json"):
        raise ValueError("Search lock belongs to a different protocol")
    if set(lock["pools"]) != {str(_directory(output, job).relative_to(output)) for job in JOBS}:
        raise ValueError("Search lock does not contain all 15 runs")
    for name, expected in lock["pools"].items():
        directory = output / name
        if digest(directory / "locked-pool.json") != expected:
            raise ValueError(f"Changed frozen pool {name}")
        for file, sha in read_json(directory / "locked-pool.json")["search_artifacts"].items():
            if digest(directory / file) != sha:
                raise ValueError(f"Changed search artifact {name}/{file}")
    return lock


def _score(output: Path, directory: Path, device: str) -> None:
    pool = read_json(directory / "locked-pool.json")
    state = StateStore.load(output / "initial-state.json")
    candidates = _raw_unique_candidates(state, pool["proposals"])
    path = directory / "evaluations.json"
    stored = read_json(path, {
        "evaluations": {}, "tool_call_count": 0, "evaluation_timing": "post_proposal_no_feedback",
        "pool_sha256": digest(directory / "locked-pool.json"),
    })
    if stored["pool_sha256"] != digest(directory / "locked-pool.json"):
        raise ValueError("Evaluation checkpoint belongs to a different frozen pool")
    tool = FullModificationScreeningTool(LockedScreeningBackend(output, device))
    decision = _evaluation_decision(state)
    evaluations = stored["evaluations"]
    pending = [candidate for candidate in candidates if candidate.id not in evaluations]
    for start in range(0, len(pending), SCORE_BATCH):
        batch = tuple(pending[start:start + SCORE_BATCH])
        result = tool.run(ToolContext(state, decision, None, batch))
        evaluations.update({item["candidate_id"]: dict(item) for item in result.payload["evaluations"]})
        stored["tool_call_count"] += 1
        write_json(path, stored)
    if set(evaluations) != {candidate.id for candidate in candidates}:
        raise ValueError("Evaluation does not cover the frozen unique candidate pool")
    write_json(path, stored)


def worker(output: Path, method: str, seed: int, device: str, phase: str) -> None:
    job = (method, seed)
    directory = _directory(output, job)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{phase}-report.json"
    previous = read_json(path, {})
    report = {
        "status": "RUNNING", "method": method, "seed": seed, "device": device,
        "attempt": previous.get("attempt", 0) + 1, "started_at": now(), "pid": os.getpid(),
    }
    write_json(path, report)
    try:
        if phase == "score":
            _score(output, directory, device)
        else:
            verify(output, require_model=method in (*AGENT_METHODS, "raw_llm"))
            os.environ["AMP_PLANNER_SEED"] = str(seed)
            result = (
                _search_agent(output, directory, method, seed, device)
                if method in AGENT_METHODS else _search_fixed(output, directory, method, seed)
            )
            artifacts = ["state.json", "model-calls.json", "evaluations.json"] if method == "feedback" else [
                "state.json", "model-calls.json", "proposal-progress.json",
            ]
            write_json(directory / "locked-pool.json", {
                **result, "method": method, "seed": seed, "locked_at": now(),
                "search_artifacts": {name: digest(directory / name) for name in artifacts if (directory / name).exists()},
            })
        report.update(status="COMPLETED")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:2500]
        report.update(status="FAILED", failure_type=failure_type(error), error=error)
        raise
    finally:
        report["finished_at"] = now()
        write_json(path, report)
        write_json(directory / f"{phase}-attempt-{report['attempt']}.json", report)


def _done(output: Path, job: tuple[str, int], phase: str) -> bool:
    directory = _directory(output, job)
    if phase == "run":
        return (directory / "locked-pool.json").is_file()
    return read_json(directory / "score-report.json", {}).get("status") == "COMPLETED"


def schedule(output: Path, phase: str, jobs, limit: int) -> None:
    pending = deque(job for job in jobs if not _done(output, job, phase))
    active = {}
    attempts = Counter()
    failed = []
    events_path = output / "scheduler-events.json"
    events = read_json(events_path, [])
    try:
        while pending or active:
            while pending and len(active) < limit:
                job = pending.popleft()
                method, seed = job
                directory = _directory(output, job)
                directory.mkdir(parents=True, exist_ok=True)
                device = f"cuda:{(METHODS.index(method) + seed - SEEDS[0]) % 2}"
                if phase == "score" and device in {gpu for _, _, gpu in active.values()}:
                    device = "cuda:1" if device == "cuda:0" else "cuda:0"
                attempts[job] += 1
                log = (directory / f"{phase}-worker.log").open("a", encoding="utf-8")
                proc = subprocess.Popen([
                    sys.executable, "-u", "-m", "experiments.buft_generation.run",
                    "--output-root", str(output), "worker", "--phase", phase,
                    "--method", method, "--seed", str(seed), "--device", device,
                ], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                active[job] = proc, log, device
                event = {"phase": phase, "event": "START", "method": method, "seed": seed,
                         "device": device, "pid": proc.pid, "at": now(), "parallelism": limit}
                events.append(event)
                write_json(events_path, events)
                print(json.dumps(event), flush=True)
            for job, (proc, log, _) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                log.close()
                del active[job]
                directory = _directory(output, job)
                result = read_json(directory / f"{phase}-report.json", {})
                kind = result.get("failure_type", "RESOURCE_OR_TRANSPORT")
                event = {"phase": phase, "event": "EXIT", "method": job[0], "seed": job[1],
                         "returncode": code, "at": now()}
                if not _done(output, job, phase):
                    event.update(failure_type=kind, error=result.get("error"))
                    if kind == "RESOURCE_OR_TRANSPORT" and attempts[job] < 4:
                        limit = min(limit, next_parallelism(limit))
                        pending.append(job)
                    else:
                        failed.append(job)
                events.append(event)
                write_json(events_path, events)
                print(json.dumps(event), flush=True)
                if kind == "CREDENTIAL_OR_CREDIT":
                    raise RuntimeError("Babelark rejected credentials or credits")
            if active:
                time.sleep(2)
    finally:
        for proc, log, _ in active.values():
            proc.terminate()
            log.close()
        for proc, _, _ in active.values():
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if failed:
        raise RuntimeError(f"{phase} incomplete for {failed}; inspect the worker reports")


def status(output: Path) -> dict:
    runs = []
    for job in JOBS:
        directory = _directory(output, job)
        proposal = read_json(directory / "run-report.json", {})
        scoring = read_json(directory / "score-report.json", {})
        if _done(output, job, "run"):
            state = "COMPLETED" if job[0] == "feedback" else scoring.get("status", "LOCKED")
        else:
            state = proposal.get("status", "PENDING")
        pool = read_json(directory / "locked-pool.json", {})
        progress = read_json(directory / "progress.json", {})
        raw_progress = read_json(directory / "proposal-progress.json", {})
        runs.append({
            "method": job[0], "seed": job[1], "status": state,
            "slots": pool.get("consumed_slots", progress.get("proposal_slots", len(raw_progress.get("proposals", [])))),
            "model_calls": pool.get("model_calls", progress.get("model_calls", 0)),
            "error": scoring.get("error") or proposal.get("error"),
        })
    return {"counts": dict(Counter(row["status"] for row in runs)), "runs": runs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("command", choices=["all", "preflight", "run", "status", "report", "worker"], nargs="?", default="all")
    parser.add_argument("--parallel", type=int, default=15)
    parser.add_argument("--phase", choices=["run", "score"])
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--device", choices=["cuda:0", "cuda:1"], default="cuda:0")
    args = parser.parse_args()
    output = args.output_root.resolve()
    if args.command == "status":
        print(json.dumps(status(output), indent=2, ensure_ascii=False))
        return
    if args.command == "worker":
        worker(output, args.method, args.seed, args.device, args.phase)
        return
    if args.parallel < 1:
        parser.error("--parallel must be positive")
    from experiments.buft_generation.report import report_results

    with (output / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command in {"all", "preflight", "run"}:
            check = preflight(output, args.device)
            print(json.dumps({
                "preflight": check["status"], "reachable": check["reachable"],
                "online_order": check["online_order"], "archived_order": check["archived_order"],
            }), flush=True)
        if args.command in {"all", "run"}:
            lock_path = output / "SEARCH_LOCK.json"
            if not lock_path.exists():
                schedule(output, "run", JOBS, min(len(JOBS), args.parallel))
                write_json(lock_path, {
                    "locked_at": now(), "protocol_sha256": digest(output / "protocol.json"),
                    "pools": {str(_directory(output, job).relative_to(output)):
                              digest(_directory(output, job) / "locked-pool.json") for job in JOBS},
                })
            verify_search_lock(output)
            schedule(output, "score", [job for job in JOBS if job[0] != "feedback"], min(2, args.parallel))
            print(json.dumps(status(output), indent=2, ensure_ascii=False))
        if args.command in {"all", "report"}:
            report_results(output)


if __name__ == "__main__":
    main()
