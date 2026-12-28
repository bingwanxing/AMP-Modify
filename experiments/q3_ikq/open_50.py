"""Run the Q3 IKQ three-seed, five-method comparison with a fixed slot budget."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

from experiments.buft_generation.run import (
    AGENT_METHODS, GENERATING, JOBS, METHODS, SEEDS, _directory, _done,
    schedule, status, verify_search_lock,
)
from experiments.extra11.run import LockedScreeningBackend, digest, failure_type, next_parallelism, now, read_json
from experiments.q3_ikq.run import ASSETS, CASE, ROOT, _filtered_knowledge_db
from generation.endpoints import api_base_url
from generation.validator import GenerationRuleValidator, OPERATION_SCHEMA
from knowledge.retrieval import SQLiteEvidenceProvider
from single_agent.ablation_benchmark import NoEvaluatorPolicyController, NoEvaluatorReasoner, NoEvaluatorScreeningTool
from single_agent.dynamic_budget import DynamicBudgetConfig
from single_agent.exp5_baselines import make_proposals, random_operations, retrieval_operations
from single_agent.exp6_pilot import write_json
from single_agent.executor import AgentExecutor
from single_agent.hybrid import HybridPlanner
from single_agent.model_client import PlannerModelConfig, PlannerModelError, create_planner_model_client, load_local_schema
from single_agent.planner import PlannerAction, PlannerConfig
from single_agent.policy import PolicyController
from single_agent.proposal_benchmark import (
    MeteredModelClient, _agent_evaluations, _agent_proposal_slot_count, _agent_proposals,
    _raw_response_schema, _validate_raw_proposal,
)
from single_agent.reasoner import LLMReasoner, LLMReasonerConfig
from single_agent.state import DesignState, GenerationRequirement, StateStore
from single_agent.tools.amp import (
    AmpToolRegistry, CandidateGenerationTool, ConstraintCheckingTool,
    MatchedPairKnowledgeTool, SequenceAnalysisTool, build_amp_tool_registry,
)
from single_agent.tools.jiayifilter import JiayiFilterConfig
from smiles.compiler import CandidateStructureCompiler

SLOTS = int(os.getenv("AMP_Q3_SLOT_BUDGET", "50"))
if SLOTS < 1:
    raise ValueError("AMP_Q3_SLOT_BUDGET must be positive")
RAW_BATCHES = tuple(min(20, SLOTS - offset) for offset in range(0, SLOTS, 20))
PLANNER = PlannerConfig(
    max_uncertainty=1.0, stagnation_limit=8, generate_budget=20, refine_budget=15, diversify_budget=20,
    slot_budget=SLOTS, parsimony_mode=True, single_edit_min_slots=70,
    edit_complexity_penalty=0.08, refine_min_delta=0.05,
)
BUDGET = DynamicBudgetConfig(
    slot_budget=PLANNER.slot_budget, minimum_evaluated_per_type=PLANNER.minimum_evaluated_per_type,
    max_type_share=PLANNER.max_type_share, max_batch_size=PLANNER.max_generation_batch,
    parsimony_mode=PLANNER.parsimony_mode, single_edit_min_slots=PLANNER.single_edit_min_slots,
    edit_complexity_penalty=PLANNER.edit_complexity_penalty,
)
DB = "knowledge_filtered.sqlite"
SEARCH_CODE = (
    "experiments/q3_ikq/open_50.py", "experiments/q3_ikq/run.py",
    "experiments/buft_generation/run.py", "experiments/extra11/run.py",
    "single_agent/ablation_benchmark.py", "single_agent/dynamic_budget.py",
    "single_agent/executor.py", "single_agent/exp5_baselines.py", "single_agent/hybrid.py",
    "single_agent/model_client.py", "single_agent/modification_space.py", "single_agent/planner.py",
    "single_agent/policy.py", "single_agent/proposal_benchmark.py", "single_agent/reasoner.py",
    "single_agent/tools/amp.py", "single_agent/tools/jiayifilter.py", "smiles/compiler.py",
    "generation/validator.py", "generation/combiner.py",
)


def _initial_state() -> DesignState:
    task = StateStore.load(CASE / "q3_ikq_state.json").task
    return DesignState.initial(
        replace(task, generation_requirement=GenerationRequirement(min_candidates=SLOTS, desired_candidates=SLOTS)),
        max_iterations=50, tool_call_budget=150,
    )


def _configured_model() -> PlannerModelConfig:
    model = PlannerModelConfig.from_env()
    model.validate()
    endpoint = urlsplit(api_base_url(model.base_url))
    if (model.model != "gpt-5.6-sol" or model.transport != "direct" or not model.api_key
            or not model.base_url or endpoint.scheme != "https" or not endpoint.hostname
            or endpoint.username is not None or endpoint.query or endpoint.fragment):
        raise ValueError("Q3 requires gpt-5.6-sol and a configured direct HTTPS planner endpoint")
    return model


def prepare(output: Path) -> None:
    model = _configured_model()
    evaluator = JiayiFilterConfig.from_environment()
    evaluator.validate()
    if evaluator.repository_root.resolve() != CASE.resolve():
        raise ValueError("Use the Q3 holdout checkpoints")
    if os.getenv("AMP_GENERATION_ASSETS_ROOT") != str(ASSETS / "generation"):
        raise ValueError("Use the Q3 generation assets")
    if os.getenv("AMP_SMILES_TEMPLATE_PATH") != str(ASSETS / "structure_templates.q3.json"):
        raise ValueError("Use the Q3 structure templates")
    state = _initial_state()
    registry = GenerationRuleValidator()
    if registry.registry["rule_version"] != "1.4.1" or len(registry.modification_types) != 20:
        raise ValueError("Unexpected Q3 registry")
    compiler = CandidateStructureCompiler()
    compiler.validate_parent_chemical_context(state.task.source_sequence, state.task.parent_chemical_context.to_dict())
    audit = _filtered_knowledge_db(output / DB)
    settings = asdict(model)
    for field in ("api_key", "seed", "relay_dir", "relay_timeout_seconds"):
        settings.pop(field)
    settings["base_url"] = api_base_url(model.base_url)
    frozen_inputs = [
        *sorted(ASSETS.rglob("*.json")), *evaluator.checkpoint_paths,
        CASE / "q3_ikq_state.json", CASE / "holdout_blocklist.json",
        output / DB, output / "knowledge_manifest.json",
    ]
    protocol = {
        "experiment": "q3_ikq_open_slots", "seed_values": SEEDS, "methods": METHODS,
        "proposal_slots": SLOTS, "raw_batches": RAW_BATCHES, "planner": asdict(PLANNER),
        "model": settings, "initial_state_fingerprint": state.fingerprint(), "knowledge_audit": audit,
        "evaluator_encoders": [str(evaluator.esm_model_path), str(evaluator.peptideclm_model_path)],
        "evaluator_batch_sizes": [evaluator.esm_batch_size, evaluator.smiles_batch_size],
        "input_hashes": {str(path): digest(path) for path in frozen_inputs},
        "search_code_hashes": {name: digest(ROOT / name) for name in SEARCH_CODE},
        "gold_access": "Only the offline report after the 15 candidate pools are locked.",
        "recommendation": "Feedback: in-loop improve qualification. Controls: all unique valid proposals.",
    }
    # Convert tuples to their JSON form for idempotent verification.
    protocol = json.loads(json.dumps(protocol))
    protocol_path = output / "protocol.json"
    state_path = output / "initial-state.json"
    if protocol_path.exists():
        if read_json(protocol_path) != protocol or StateStore.load(state_path).fingerprint() != state.fingerprint():
            raise ValueError("Q3 inputs or settings changed after freeze")
        return
    StateStore.save(state_path, state)
    write_json(protocol_path, protocol)


def _client(directory: Path, method: str, seed: int) -> MeteredModelClient:
    model = replace(_configured_model(), seed=seed)
    return MeteredModelClient(create_planner_model_client(model), directory / "model-calls.json", purpose=method)


def _knowledge(output: Path) -> SQLiteEvidenceProvider:
    return SQLiteEvidenceProvider(output / DB)


def _agent_search(output: Path, directory: Path, method: str, seed: int, device: str) -> dict:
    checkpoint = directory / "state.json"
    state = StateStore.load(checkpoint if checkpoint.exists() else output / "initial-state.json")
    client = _client(directory, method, seed)
    reasoner_config = LLMReasonerConfig(max_attempts=3, schema_hint=True, policy_hint=True, parsimony_prompt=True)
    provider = _knowledge(output)
    if method == "feedback":
        reasoner = LLMReasoner(client, config=reasoner_config)
        policy = PolicyController(PLANNER)
        registry = build_amp_tool_registry(
            screening_backend=LockedScreeningBackend(output, device), knowledge_provider=provider, budget_config=BUDGET,
        )
    else:
        reasoner = NoEvaluatorReasoner(client, config=reasoner_config, unrestricted_actions=True)
        policy = NoEvaluatorPolicyController(PLANNER, unrestricted_actions=True)
        registry = AmpToolRegistry((
            SequenceAnalysisTool(), MatchedPairKnowledgeTool(provider=provider),
            CandidateGenerationTool(budget_config=BUDGET), ConstraintCheckingTool(), NoEvaluatorScreeningTool(),
        ))
    planner = HybridPlanner(reasoner, policy_controller=policy)
    executor = AgentExecutor(tool_registry=registry)
    slots = _agent_proposal_slot_count(state)
    terminated = bool(state.memory.decision_history and state.memory.decision_history[-1]["action"] == PlannerAction.STOP.value)
    stop_reason = "ITERATION_BUDGET"
    while slots < SLOTS and state.search.budget.remaining_iterations and not terminated:
        decision = planner.plan(state)
        if decision.action in GENERATING:
            decision = replace(decision, generation_budget=min(decision.generation_budget, SLOTS - slots))
        if len(decision.tools_to_call) > state.search.budget.tool_calls_remaining:
            stop_reason = "TOOL_CALL_BUDGET"
            break
        result = executor.execute(state, decision, checkpoint_path=checkpoint)
        state = result.state
        slots = _agent_proposal_slot_count(state)
        terminated = result.terminal
        write_json(directory / "progress.json", {
            "proposal_slots": slots, "model_calls": len(client.records), "iteration": state.search.iteration,
        })
    if slots == SLOTS:
        stop_reason = "PROPOSAL_BUDGET"
    elif terminated:
        stop_reason = "POLICY_STOP"
    evaluations = _agent_evaluations(state.candidates.candidates)
    if method == "feedback":
        write_json(directory / "evaluations.json", {
            "evaluations": evaluations, "tool_call_count": 0, "evaluation_timing": "in_loop",
        })
    elif evaluations or any(d["action"] == PlannerAction.VERIFY.value for d in state.memory.decision_history):
        raise ValueError("No-evaluator received in-loop feedback")
    return {
        "proposals": _agent_proposals(state), "consumed_slots": slots, "model_calls": len(client.records),
        "stop_reason": stop_reason, "iterations": state.search.iteration,
    }


def _request_raw(client: MeteredModelClient, state: DesignState, batch: int) -> list:
    count = RAW_BATCHES[batch]
    schema = _raw_response_schema(state.task.hard_constraints.max_edits)
    array = schema["properties"]["candidates"]
    array.update(minItems=count, maxItems=count)
    array["items"]["properties"]["operations"]["items"] = load_local_schema(OPERATION_SCHEMA)
    prompt = json.dumps({
        "task": state.task.to_dict(), "batch_index": batch + 1, "batch_count": len(RAW_BATCHES),
        "candidate_count": count,
        "instruction": (
            f"Propose exactly {count} scientifically promising and internally diverse AMP modification candidates. "
            "Use the supplied operation schema, one-based positions and at most hard_constraints.max_edits added "
            "operations relative to the declared parent chemistry. This batch is independent. Return only schema fields."
        ),
    }, ensure_ascii=True, sort_keys=True)
    last_error = None
    for _ in range(2):
        try:
            payload = client.complete_json(
                system_prompt="You propose chemical modifications for an antimicrobial peptide using the supplied task and operation schema. "
                "You have no tools, retrieval, earlier proposals or scores.",
                user_prompt=prompt, schema=schema, schema_name="q3_raw_llm_proposals",
            ).payload
            candidates = payload.get("candidates")
            if not isinstance(candidates, list) or len(candidates) != count:
                raise ValueError(f"Raw-LLM batch {batch + 1} must contain {count} proposals")
            return candidates
        except (PlannerModelError, ValueError, TypeError) as exc:
            last_error = exc
            if failure_type(str(exc)) == "CREDENTIAL_OR_CREDIT":
                raise
    raise ValueError(f"Raw-LLM batch {batch + 1}: {last_error}") from last_error


def _raw_search(directory: Path, state: DesignState, seed: int) -> dict:
    client = _client(directory, "raw_llm", seed)
    path = directory / "proposal-progress.json"
    progress = read_json(path, {"completed_batches": 0, "proposals": [], "state": state.fingerprint()})
    proposals = progress["proposals"]
    completed = progress["completed_batches"]
    if progress["state"] != state.fingerprint() or len(proposals) != sum(RAW_BATCHES[:completed]):
        raise ValueError("Raw-LLM checkpoint differs from the frozen run")
    seen = {p["operation_signature"] for p in proposals if p["operation_signature"]}
    for batch in range(completed, len(RAW_BATCHES)):
        for raw in _request_raw(client, state, batch):
            row = _validate_raw_proposal(
                state, raw, proposal_index=len(proposals) + 1, batch_index=batch + 1, seen_signatures=seen,
            )
            proposals.append(row)
            if row["operation_signature"]:
                seen.add(row["operation_signature"])
        progress["completed_batches"] = batch + 1
        write_json(path, progress)
    return {"proposals": proposals, "consumed_slots": SLOTS, "model_calls": len(client.records)}


def _search(output: Path, directory: Path, method: str, seed: int, device: str) -> dict:
    if method in AGENT_METHODS:
        return _agent_search(output, directory, method, seed, device)
    state = StateStore.load(output / "initial-state.json")
    if method == "raw_llm":
        return _raw_search(directory, state, seed)
    metadata = None
    if method == "retrieval_only":
        operations, metadata = retrieval_operations(state, provider=_knowledge(output))
    else:
        operations = random_operations(state, seed)
    proposals, _ = make_proposals(state, operations[:SLOTS], method)
    return {"proposals": proposals[:SLOTS], "consumed_slots": SLOTS, "model_calls": 0, "retrieval": metadata}


def worker(output: Path, method: str, seed: int, device: str) -> None:
    job = method, seed
    if job not in JOBS:
        raise ValueError("Invalid Q3 method or seed")
    directory = _directory(output, job)
    path = directory / "run-report.json"
    report = {
        "method": method, "seed": seed, "device": device, "status": "RUNNING",
        "started_at": now(), "attempt": read_json(path, {}).get("attempt", 0) + 1,
    }
    write_json(path, report)
    try:
        os.environ["AMP_PLANNER_SEED"] = str(seed)
        result = _search(output, directory, method, seed, device)
        proposals = result["proposals"]
        if len(proposals) != result["consumed_slots"] or len(proposals) > SLOTS:
            raise ValueError("Q3 proposal budget or ledger mismatch")
        for slot in range(len(proposals) + 1, SLOTS + 1):
            proposals.append({
                "proposal_index": slot, "candidate_id": None, "normalized_operations": None,
                "operation_signature": None, "status": "NO_CANDIDATE", "error": "STOPPED_BEFORE_BUDGET",
            })
        artifacts = ("state.json", "model-calls.json", "evaluations.json", "proposal-progress.json")
        write_json(directory / "locked-pool.json", {
            **result, "method": method, "seed": seed, "locked_at": now(),
            "search_artifacts": {name: digest(directory / name) for name in artifacts if (directory / name).exists()},
        })
        report.update(status="COMPLETED", proposal_slots=result["consumed_slots"])
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:2000]
        report.update(status="FAILED", error=error, failure_type=failure_type(error))
        raise
    finally:
        report["finished_at"] = now()
        write_json(path, report)
        write_json(directory / f"run-attempt-{report['attempt']}.json", report)


def _launch(output: Path, job: tuple[str, int]) -> int:
    method, seed = job
    directory = _directory(output, job)
    directory.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{(METHODS.index(method) + seed - SEEDS[0]) % 2}"
    print(f"START {method} seed{seed} {device}", flush=True)
    with (directory / "run-worker.log").open("a", encoding="utf-8") as log:
        process = subprocess.run([
            sys.executable, "-u", "-m", "experiments.q3_ikq.open_50", "--output-root", str(output),
            "worker", "--method", method, "--seed", str(seed), "--device", device,
        ], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return process.returncode


def _search_all(output: Path, limit: int) -> None:
    pending = [job for job in JOBS if not _done(output, job, "run")]
    permanent_failures = []
    for _ in range(4):
        if not pending:
            break
        retry = []
        with ThreadPoolExecutor(max_workers=limit) as executor:
            active = {executor.submit(_launch, output, job): job for job in pending}
            for task in as_completed(active):
                job = active[task]
                if task.result() == 0 and _done(output, job, "run"):
                    print(f"LOCKED {job[0]} seed{job[1]}", flush=True)
                    continue
                report = read_json(_directory(output, job) / "run-report.json", {})
                kind = report.get("failure_type", "RESOURCE_OR_TRANSPORT")
                print(f"FAILED {job[0]} seed{job[1]} {kind}: {report.get('error')}", flush=True)
                if kind == "RESOURCE_OR_TRANSPORT":
                    retry.append(job)
                else:
                    permanent_failures.append(job)
                if kind == "CREDENTIAL_OR_CREDIT":
                    for future in active:
                        future.cancel()
                    raise RuntimeError("Babelark rejected credentials or credits")
        pending = retry
        if pending:
            limit = min(limit, next_parallelism(limit))
    if pending or permanent_failures:
        raise RuntimeError(f"Q3 search incomplete for {pending + permanent_failures}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("command", choices=("all", "prepare", "status", "report", "worker"), nargs="?", default="all")
    parser.add_argument("--parallel", type=int, default=15)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--device", choices=("cuda:0", "cuda:1"))
    args = parser.parse_args()
    output = args.output_root.resolve()
    if args.command == "status":
        print(json.dumps(status(output), ensure_ascii=False, indent=2))
        return
    if args.command == "worker":
        worker(output, args.method, args.seed, args.device)
        return
    if args.parallel < 1:
        parser.error("--parallel must be positive")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command in {"all", "prepare"}:
            prepare(output)
            print(f"Prepared Q3 IKQ protocol with {SLOTS} slots", flush=True)
        if args.command == "all":
            seal = output / "SEARCH_LOCK.json"
            if not seal.exists():
                _search_all(output, min(len(JOBS), args.parallel))
                write_json(seal, {
                    "locked_at": now(), "protocol_sha256": digest(output / "protocol.json"),
                    "pools": {str(_directory(output, job).relative_to(output)):
                              digest(_directory(output, job) / "locked-pool.json") for job in JOBS},
                })
            verify_search_lock(output)
            schedule(output, "score", [job for job in JOBS if job[0] != "feedback"], min(2, args.parallel))
        if args.command in {"all", "report"}:
            from experiments.q3_ikq.report_open_50 import report
            report(output)


if __name__ == "__main__":
    main()
