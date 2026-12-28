"""Run eleven independent parent-only Agent searches in sequential seed batches."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
from typing import Any

from generation.endpoints import api_base_url
from generation.modification_events import modification_event_from_operation
from knowledge.retrieval import SQLiteEvidenceProvider
from single_agent.executor import AgentExecutor
from single_agent.exp6_benchmark import AuditedHybridPlanner
from single_agent.exp6_pilot import AuditedPlannerClient, write_json
from single_agent.model_client import PlannerModelConfig
from single_agent.planner import PlannerAction, PlannerConfig
from single_agent.policy import PolicyController
from single_agent.proposal_benchmark import _agent_proposal_slot_count
from single_agent.reasoner import LLMReasoner, LLMReasonerConfig
from single_agent.state import DesignState, StateStore, TaskSpec
from single_agent.tools.amp import build_amp_tool_registry
from single_agent.tools.jiayifilter import JiayiFilterConfig, JiayiFilterScreeningBackend
from smiles.compiler import CandidateStructureCompiler

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PANEL = ROOT / "outputs/extra_cases/q8_extra_11/cases.json"
DEFAULT_DB = ROOT / "artifacts/knowledge/v1.0.0/amp_matched_pairs.sqlite"
SEEDS = (42, 43, 44)
BUDGET = {"proposal_slots": 100, "max_iterations": 50, "tool_calls": 150, "max_edits": 2}
GENERATION_ACTIONS = {PlannerAction.GENERATE, PlannerAction.REFINE, PlannerAction.DIVERSIFY}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def parent_only_inputs(panel_path: Path) -> dict[str, Any]:
    """Allowlist parent fields; never transfer modified structures, labels or predictions."""
    panel = read_json(panel_path)
    cases = []
    for raw in panel["cases"]:
        parent = raw["scoring_input"]["parent"]
        cases.append({
            "case_id": raw["case_id"], "source_sequence": parent["seq"],
            "target_family": raw["primary_organism_head"],
            "parent_amidated": bool(parent.get("amide", False)),
            "parent_acyl": parent.get("acyl"),
            "parent_fidelity": "linear_monomer_proxy" if parent.get("no_smiles") else "sequence_and_termini",
        })
    ids = [case["case_id"] for case in cases]
    if len(cases) != 11 or len(set(ids)) != 11:
        raise ValueError("This experiment requires eleven distinct endpoint IDs")
    return {"cases": cases, "blocked_dois": sorted({case["doi"] for case in panel["cases"]})}


def make_initial_state(case: dict[str, Any]) -> DesignState:
    sequence = case["source_sequence"]
    inherited = []
    if case["parent_amidated"]:
        inherited.append({"type": "C_TERMINAL_AMIDATION"})
    if case["parent_acyl"] == "Ac":
        inherited.append({"type": "N_TERMINAL_ACETYLATION"})
    elif case["parent_acyl"] is not None:
        raise ValueError(f"Unsupported parent acyl group: {case['parent_acyl']}")
    task = {
        "source_sequence": sequence, "target_family": case["target_family"],
        "objective": {"property": "antimicrobial_activity", "direction": "improve", "target_delta": None},
        "secondary_objectives": [],
        "hard_constraints": {
            "allowed_edit_types": ["ALL_EXECUTABLE_MODIFICATIONS"],
            "forbidden_residues": [], "length_range": [len(sequence), len(sequence)],
            "max_edits": BUDGET["max_edits"],
        },
        "generation_requirement": {"min_candidates": 100, "desired_candidates": 100},
    }
    if inherited:
        compiled = CandidateStructureCompiler().compile_operations(sequence, inherited)
        task["parent_chemical_context"] = {
            "isomeric_smiles": compiled.isomeric_smiles,
            "modification_events": [modification_event_from_operation(op) for op in inherited],
            "reconstruction_operations": inherited,
        }
    return DesignState.initial(TaskSpec.from_dict(task), max_iterations=50, tool_call_budget=150)


def excluded_evidence(database: Path, inputs: dict[str, Any]) -> list[str]:
    terms = [doi.lower() for doi in inputs["blocked_dois"]]
    terms.extend(case["source_sequence"].lower() for case in inputs["cases"])
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        rows = connection.execute("SELECT evidence_id, card_json FROM evidence_cards")
        return sorted(evidence_id for evidence_id, text in rows if any(term in text.lower() for term in terms))


class ExcludedEvidenceProvider:
    def __init__(self, database: Path, excluded: list[str]):
        self.provider = SQLiteEvidenceProvider(database)
        self.excluded = excluded

    def build_bundle(self, query):
        query = {**query, "exclude_evidence_ids": sorted(set(query["exclude_evidence_ids"]) | set(self.excluded))}
        return self.provider.build_bundle(query)


class LockedScreeningBackend:
    """Keep independent planner processes while allowing one evaluator per GPU."""

    def __init__(self, experiment: Path, device: str):
        self.device = device
        self.locks = experiment / ".evaluator-locks"
        self.config = replace(JiayiFilterConfig.from_environment(), device=device)

    def evaluate(self, state, candidates):
        if not candidates:
            return []
        self.locks.mkdir(exist_ok=True)
        with (self.locks / (self.device.replace(":", "-") + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                return JiayiFilterScreeningBackend(self.config).evaluate(state, candidates)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


def failure_type(error: str) -> str:
    lower = error.lower()
    if any(item in lower for item in ("http 402", "http 401", "http 403")):
        return "CREDENTIAL_OR_CREDIT"
    if any(item in lower for item in ("out of memory", "cuda error", "resource temporarily unavailable", "http 429", "http 500", "http 502", "http 503", "http 504", "timed out", "timeout", "transport failed", "killed by signal")):
        return "RESOURCE_OR_TRANSPORT"
    return "SCIENTIFIC_OR_SCHEMA"


def next_parallelism(current: int) -> int:
    return next((value for value in (6, 3, 1) if value < current), 1)


def experiment_protocol(inputs, config, allow_x6_proxy):
    return {
        "experiment_id": "extra11_parent_only_feedback_v1",
        "case_ids": [case["case_id"] for case in inputs["cases"]],
        "seeds": list(SEEDS), "seed_order": "finish current seed before launching the next",
        "arm": "Feedback", "objective": "improve antimicrobial_activity for every case",
        "model": config.model, "api_base_url": api_base_url(config.base_url),
        "temperature": 1.0, "top_p": 1.0, "budget": BUDGET,
        "max_output_tokens": config.max_output_tokens, "timeout_seconds": 300,
        "schema_strict": config.schema_strict, "reasoning_effort": config.reasoning_effort,
        "stream": config.stream,
        "planner_max_attempts_per_decision": 3, "post_budget_fill": False,
        "x6_linear_monomer_proxy_accepted": allow_x6_proxy,
        "search_inputs": "allowlisted parent fields only; no modified target, literature label, MIC, predictions, or case title",
        "evaluation": "default Ours-v8 seed20260729 five-fold ensemble",
        "limitations": [
            "X6 uses a linear monomer proxy for the unavailable tetra-branched parent.",
            "The supplied panel contains mixed target structure fidelity; these searches do not reproduce its 25-checkpoint scoring protocol.",
            "No literal literature-recall score is inferred for uncompiled/unsupported target structures.",
        ],
    }


def prepare(experiment: Path, panel: Path, database: Path, allow_x6_proxy: bool):
    inputs = parent_only_inputs(panel)
    if any(case["parent_fidelity"] == "linear_monomer_proxy" for case in inputs["cases"]) and not allow_x6_proxy:
        raise ValueError("X6 requires explicit --allow-x6-proxy acceptance")
    config = PlannerModelConfig.from_env()
    if config.transport != "direct" or not config.api_key:
        raise ValueError("A direct planner transport and API key are required")
    JiayiFilterConfig.from_environment().validate()
    protocol = experiment_protocol(inputs, config, allow_x6_proxy)
    inputs["excluded_evidence_ids"] = excluded_evidence(database, inputs)
    inputs["database"] = str(database.resolve())
    inputs["database_sha256"] = digest(database)
    inputs["panel_sha256"] = digest(panel)
    experiment.mkdir(parents=True, exist_ok=True)
    for name, value in (("protocol.json", protocol), ("parent-inputs.json", inputs)):
        path = experiment / name
        if path.exists() and read_json(path) != value:
            raise ValueError(f"Refusing to change a running experiment's {name}")
        write_json(path, value)
    for case in inputs["cases"]:
        state = make_initial_state(case)
        path = experiment / "inputs" / (case["case_id"] + ".json")
        if path.exists() and StateStore.load(path).fingerprint() != state.fingerprint():
            raise ValueError(f"Initial state differs: {path}")
        StateStore.save(path, state)
    return inputs


def worker(experiment: Path, case_id: str, seed: int, device: str):
    inputs = read_json(experiment / "parent-inputs.json")
    protocol = read_json(experiment / "protocol.json")
    case = next(case for case in inputs["cases"] if case["case_id"] == case_id)
    directory = experiment / f"seed{seed}" / case_id
    directory.mkdir(parents=True, exist_ok=True)
    previous = read_json(directory / "run-report.json", {})
    if previous.get("status") == "COMPLETED":
        return previous
    state_path = directory / "state.json"
    state = StateStore.load(state_path if state_path.exists() else experiment / "inputs" / f"{case_id}.json")
    StateStore.save(state_path, state)
    config = replace(PlannerModelConfig.from_env(), model=protocol["model"], seed=seed,
                     temperature=1.0, top_p=1.0, timeout_seconds=300)
    os.environ.update({"AMP_PLANNER_SEED": str(seed), "AMP_GENERATION_SEED": str(seed)})
    client = AuditedPlannerClient(config, directory / "model-calls.json", recover_json_preamble=True,
                                 http_retry_limit=0, timeout_retry_limit=1)
    client.records = read_json(directory / "model-calls.json", [])
    planner = AuditedHybridPlanner(
        LLMReasoner(client, config=LLMReasonerConfig(max_attempts=3)),
        policy_controller=PolicyController(PlannerConfig(
            max_uncertainty=1.0, stagnation_limit=50,
            generate_budget=20, refine_budget=20, diversify_budget=20,
        )),
    )
    executor = AgentExecutor(tool_registry=build_amp_tool_registry(
        screening_backend=LockedScreeningBackend(experiment, device),
        knowledge_provider=ExcludedEvidenceProvider(Path(inputs["database"]), inputs["excluded_evidence_ids"]),
    ))
    report = {
        "status": "RUNNING", "case_id": case_id, "seed": seed,
        "attempt": previous.get("attempt", 0) + 1, "model": config.model,
        "device": device, "started_at": now(), "pid": os.getpid(),
        "parent_fidelity": case["parent_fidelity"], "resumed_iteration": state.search.iteration,
    }
    write_json(directory / "run-report.json", report)
    stop_reason = "ITERATION_BUDGET"
    try:
        while state.search.budget.remaining_iterations > 0:
            slots = _agent_proposal_slot_count(state)
            if slots >= BUDGET["proposal_slots"]:
                stop_reason = "PROPOSAL_BUDGET"
                break
            decision = planner.plan(state)
            if decision.action in GENERATION_ACTIONS:
                decision = replace(decision, generation_budget=min(decision.generation_budget, 100 - slots))
            result = executor.execute(state, decision, checkpoint_path=state_path)
            state = result.state
            progress = {
                "timestamp": now(), "iteration": state.search.iteration,
                "proposal_slots": _agent_proposal_slot_count(state),
                "candidates": state.search.candidate_statistics.num_generated,
                "evaluated": sum(c.external_evaluation is not None for c in state.candidates.candidates),
                "tool_calls_remaining": state.search.budget.tool_calls_remaining,
            }
            write_json(directory / "progress.json", progress)
            print(json.dumps(progress), flush=True)
            if result.terminal:
                stop_reason = "POLICY_STOP: " + str(planner.policy(state).terminal_reason)
                break
        if _agent_proposal_slot_count(state) >= BUDGET["proposal_slots"]:
            stop_reason = "PROPOSAL_BUDGET"
        report.update(status="COMPLETED", stop_reason=stop_reason)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:2500]
        report.update(status="FAILED", error=error, failure_type=failure_type(error))
    finally:
        report.update(
            finished_at=now(), model_calls=len(client.records),
            invalid_calls=sum(record["status"] != "VALID" for record in client.records),
            proposal_slots=_agent_proposal_slot_count(state),
            candidates=state.search.candidate_statistics.num_generated,
            valid=state.search.candidate_statistics.num_valid,
            evaluated=sum(c.external_evaluation is not None for c in state.candidates.candidates),
            qualified=state.search.candidate_statistics.num_qualified,
            iterations=state.search.iteration, tool_calls=150 - state.search.budget.tool_calls_remaining,
        )
        write_json(directory / "run-report.json", report)
        write_json(directory / f"attempt-{report['attempt']}.json", report)
    return report


def summarize(experiment: Path):
    protocol = read_json(experiment / "protocol.json")
    rows = []
    for seed in protocol["seeds"]:
        for case in protocol["case_ids"]:
            directory = experiment / f"seed{seed}" / case
            report = read_json(directory / "run-report.json", {"status": "PENDING", "case_id": case, "seed": seed})
            progress = read_json(directory / "progress.json")
            if report["status"] == "RUNNING" and progress:
                report = {**report, **progress}
            rows.append(report)
    result = {
        "updated_at": now(), "required": len(rows),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "seeds": {str(seed): dict(Counter(row["status"] for row in rows if row["seed"] == seed)) for seed in SEEDS},
        "runs": rows,
    }
    write_json(experiment / "summary.json", result)
    return result


def run_batch(experiment: Path, parallelism: int, devices: list[str], *,
              worker_module: str = "experiments.extra11.run"):
    inputs = read_json(experiment / "parent-inputs.json")
    case_ids = [case["case_id"] for case in inputs["cases"]]
    active: dict[str, tuple[subprocess.Popen, Any]] = {}
    scheduler = read_json(experiment / "scheduler.json", {})
    limit = min(parallelism, scheduler.get("parallelism", parallelism))
    events = scheduler.get("events", [])
    def save(seed, status):
        write_json(experiment / "scheduler.json", {
            "status": status, "pid": os.getpid(), "updated_at": now(),
            "seed": seed, "parallelism": limit, "active_cases": list(active), "events": events,
        })
        summarize(experiment)
    try:
        for seed in SEEDS:
            pending = deque(case_ids)
            attempts = Counter()
            failed_cases = []
            events.append({"timestamp": now(), "event": "SEED_START", "seed": seed, "parallelism": limit})
            while pending or active:
                while pending and len(active) < limit:
                    case_id = pending.popleft()
                    report = read_json(experiment / f"seed{seed}" / case_id / "run-report.json", {})
                    if report.get("status") == "COMPLETED":
                        continue
                    attempts[case_id] += 1
                    directory = experiment / f"seed{seed}" / case_id
                    directory.mkdir(parents=True, exist_ok=True)
                    log = (directory / "worker.log").open("a")
                    device = devices[case_ids.index(case_id) % len(devices)]
                    process = subprocess.Popen([
                        sys.executable, "-u", "-m", worker_module, "worker",
                        "--output-root", str(experiment), "--case", case_id,
                        "--seed", str(seed), "--device", device,
                    ], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    active[case_id] = process, log
                    print(f"seed{seed} START {case_id} pid={process.pid} device={device} concurrency={limit}", flush=True)
                finished = [(case_id, process.returncode) for case_id, (process, _) in active.items() if process.poll() is not None]
                for case_id, exit_code in finished:
                    process, log = active.pop(case_id)
                    log.close()
                    path = experiment / f"seed{seed}" / case_id / "run-report.json"
                    report = read_json(path, {})
                    if report.get("status") in {None, "RUNNING"}:
                        error = f"Worker killed by signal {-exit_code}" if exit_code < 0 else f"Worker exited {exit_code} before report completion"
                        report = {"status": "FAILED", "case_id": case_id, "seed": seed, "error": error,
                                  "failure_type": failure_type(error), "finished_at": now()}
                        write_json(path, report)
                    print(f"seed{seed} FINISH {case_id}: {report['status']} slots={report.get('proposal_slots')} candidates={report.get('candidates')}", flush=True)
                    if report["status"] == "COMPLETED":
                        continue
                    kind = report.get("failure_type")
                    if kind == "CREDENTIAL_OR_CREDIT":
                        raise RuntimeError("API credential or credit failure; stopping new jobs")
                    if kind == "RESOURCE_OR_TRANSPORT" and attempts[case_id] < 4:
                        old = limit
                        limit = next_parallelism(limit)
                        events.append({"timestamp": now(), "event": "REDUCE_PARALLELISM", "seed": seed,
                                       "case": case_id, "from": old, "to": limit, "error": report.get("error")})
                        pending.append(case_id)
                        print(f"Reducing parallelism {old}->{limit}; resume {case_id} from checkpoint", flush=True)
                    else:
                        failed_cases.append(case_id)
                save(seed, "RUNNING")
                if pending or active:
                    time.sleep(2)
            events.append({"timestamp": now(), "event": "SEED_FINISH", "seed": seed, "failed_cases": failed_cases})
            save(seed, "RUNNING")
            if failed_cases:
                raise RuntimeError(f"seed{seed} has unresolved failures: {failed_cases}; later seeds were not started")
        save(SEEDS[-1], "COMPLETED")
    except BaseException as exc:
        for process, _ in active.values():
            process.terminate()
        for process, log in active.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log.close()
        active.clear()
        events.append({"timestamp": now(), "event": "SCHEDULER_STOP", "error": f"{type(exc).__name__}: {exc}"})
        save(seed if 'seed' in locals() else None, "STOPPED")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "worker", "status", "report"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--allow-x6-proxy", action="store_true")
    parser.add_argument("--parallel", type=int, default=11)
    parser.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    parser.add_argument("--case")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    experiment = args.output_root.resolve()
    if args.command == "status":
        result = summarize(experiment)
        print(json.dumps({key: value for key, value in result.items() if key != "runs"}, indent=2))
    elif args.command == "report":
        from experiments.extra11.report import build_report
        result = build_report(experiment)
        print(json.dumps({key: result[key] for key in (
            "runs", "full_proposal_budget_runs", "proposal_slots",
            "sum_of_within_run_unique_candidates", "validation_status",
        )}, indent=2))
    elif args.command == "worker":
        report = worker(experiment, args.case, args.seed, args.device)
        print(json.dumps(report), flush=True)
        raise SystemExit(0 if report["status"] == "COMPLETED" else 1)
    else:
        if not 1 <= args.parallel <= 11:
            parser.error("--parallel must be in 1..11")
        experiment.mkdir(parents=True, exist_ok=True)
        with (experiment / ".scheduler.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare(experiment, args.panel, args.database, args.allow_x6_proxy)
            if args.command == "run":
                signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
                run_batch(experiment, args.parallel, args.devices)
            else:
                print(json.dumps({"status": "PREPARED", "output_root": str(experiment)}))


if __name__ == "__main__":
    main()
