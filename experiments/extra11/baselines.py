"""Run Raw-LLM, Retrieval-only and Registry-Random controls on frozen extra11 inputs."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path
import signal
from typing import Any

from generation.endpoints import api_base_url
from single_agent.exp5_baselines import make_proposals, random_operations, retrieval_operations
from single_agent.model_client import DirectPlannerModelClient, PlannerModelConfig
from single_agent.proposal_benchmark import (
    RAW_BATCH_COUNT, RAW_BATCH_SIZE, _raw_response_schema, _raw_unique_candidates,
    _request_raw_batch, _validate_raw_proposal, _evaluation_decision,
)
from single_agent.state import StateStore
from single_agent.tools import ToolContext
from single_agent.tools.amp import FullModificationScreeningTool
from single_agent.tools.jiayifilter import JiayiFilterConfig
from experiments.extra11.run import (
    ROOT, SEEDS, ExcludedEvidenceProvider, LockedScreeningBackend,
    digest, failure_type, now, read_json, run_batch, summarize, write_json,
)

METHODS = ("raw_llm", "retrieval_only", "random")
DEFAULT_SOURCE = ROOT / "outputs/extra11_feedback_seed42_44_20261206"
DEFAULT_OUTPUT = ROOT / "outputs/extra11_baselines_seed42_44_20261206"
RAW_SCHEMA = _raw_response_schema(2)


class RawCallLedger:
    """Audit raw proposal calls; no scores, retrieval or prior batches enter prompts."""

    def __init__(self, config: PlannerModelConfig, path: Path):
        self.client = DirectPlannerModelClient(config)
        self.path = path
        self.records = read_json(path, [])

    def complete_json(self, **kwargs):
        row = {"call_index": len(self.records) + 1, "started_at": now(), **kwargs}
        row.pop("schema")
        try:
            result = self.client.complete_json(**kwargs)
            row.update(status="SUCCESS", response_id=result.response_id,
                       response_model=result.response_model, usage=result.usage,
                       parsed_payload=dict(result.payload))
            return result
        except Exception as exc:
            row.update(status="ERROR", error=f"{type(exc).__name__}: {exc}"[:2500])
            raise
        finally:
            row["finished_at"] = now()
            self.records.append(row)
            write_json(self.path, self.records)


def freeze_protocol(source: Path, experiment: Path):
    previous = read_json(source / "protocol.json")
    parent_inputs = read_json(source / "parent-inputs.json")
    validation = read_json(source / "validation.json")
    if validation["status"] != "PASSED":
        raise ValueError("Feedback experiment must pass final validation first")
    config = PlannerModelConfig.from_env()
    if config.transport != "direct" or not config.api_key:
        raise ValueError("Direct model API access is required for Raw-LLM")
    if config.model != previous["model"] or api_base_url(config.base_url) != previous["api_base_url"]:
        raise ValueError("Controls must use the same model and API endpoint as Feedback")
    if digest(Path(parent_inputs["database"])) != parent_inputs["database_sha256"]:
        raise ValueError("The frozen knowledge database changed")
    cfg = JiayiFilterConfig.from_environment()
    cfg.validate()
    for filename, expected in validation["evaluator_checkpoint_hashes"].items():
        if digest(Path(filename)) != expected:
            raise ValueError(f"Feedback evaluator changed: {filename}")
    if {str(path) for path in cfg.checkpoint_paths} != set(validation["evaluator_checkpoint_hashes"]):
        raise ValueError("Evaluator checkpoint paths differ from Feedback")
    protocol = {
        **previous, "experiment_id": "extra11_three_baselines_v1", "arm": "three_baselines",
        "source_feedback": str(source), "source_protocol_sha256": digest(source / "protocol.json"),
        "methods": list(METHODS), "methods_per_worker": "sequential, in listed order",
        "seed_order": "finish all three methods for all eleven cases before next seed",
        "raw_llm": {
            "batches": 5, "slots_per_batch": 20, "batch_feedback": False,
            "max_attempts_per_batch": 2, "temperature": 1.0, "top_p": 1.0,
            "max_output_tokens": previous["max_output_tokens"],
            "schema_strict": previous["schema_strict"],
            "prompt_protocol": "single_agent.proposal_benchmark._request_raw_batch",
        },
        "retrieval_only": "first ten historical operations per legal type; round-robin; no parameter/position transfer; no refill; deterministic across seeds",
        "random": "seeded uniform legal type, uniform operation within type, uniform one or two edits; with replacement; no refill",
        "evaluation_timing": "after proposal pool is locked; no evaluator-adaptive selection or retry",
        "encoder_manifest": read_json(ROOT / ".screening-cache/encoder_download_manifest.json"),
        "schema_sha256": digest(ROOT / "generation/schemas/operation.schema.json"),
        "candidate_accounting": "100 fixed proposal slots, including invalid/duplicate/unfilled; unique pools evaluated in batches of twenty",
    }
    experiment.mkdir(parents=True, exist_ok=True)
    for filename, payload in (("protocol.json", protocol), ("parent-inputs.json", parent_inputs)):
        path = experiment / filename
        if path.exists() and read_json(path) != payload:
            raise ValueError(f"Refusing to change existing baseline protocol: {filename}")
        write_json(path, payload)
    for case in parent_inputs["cases"]:
        case_id = case["case_id"]
        original = source / "inputs" / f"{case_id}.json"
        destination = experiment / "inputs" / original.name
        if destination.exists() and digest(destination) != digest(original):
            raise ValueError(f"Input differs from Feedback: {case_id}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(original.read_bytes())
    return protocol


def raw_proposals(state, directory: Path, config: PlannerModelConfig):
    ledger = RawCallLedger(config, directory / "model-calls.json")
    progress_path = directory / "proposal-progress.json"
    progress = read_json(progress_path, {"completed_batches": 0, "proposals": [], "state_fingerprint": state.fingerprint()})
    if progress["state_fingerprint"] != state.fingerprint():
        raise ValueError("Raw-LLM initial state changed")
    for batch in range(progress["completed_batches"], RAW_BATCH_COUNT):
        payload = _request_raw_batch(ledger, state, RAW_SCHEMA, batch_index=batch)
        raw = payload.get("candidates")
        if not isinstance(raw, list) or len(raw) != RAW_BATCH_SIZE:
            raise ValueError("Raw-LLM must return exactly twenty proposals per batch")
        seen = {row["operation_signature"] for row in progress["proposals"] if row.get("operation_signature")}
        for item in raw:
            row = _validate_raw_proposal(state, item, proposal_index=len(progress["proposals"]) + 1,
                                         batch_index=batch + 1, seen_signatures=seen)
            progress["proposals"].append(row)
            if row.get("operation_signature"):
                seen.add(row["operation_signature"])
        progress["completed_batches"] = batch + 1
        write_json(progress_path, progress)
    return progress["proposals"], _raw_unique_candidates(state, progress["proposals"]), {"model_calls": len(ledger.records)}


def evaluate_pool(state, candidates, directory: Path, backend: LockedScreeningBackend):
    path = directory / "evaluations.json"
    checkpoint = read_json(path, {"evaluations": {}, "tool_call_count": 0})
    pending = [candidate for candidate in candidates if candidate.id not in checkpoint["evaluations"]]
    tool = FullModificationScreeningTool(backend)
    for offset in range(0, len(pending), 20):
        batch = tuple(pending[offset:offset + 20])
        result = tool.run(ToolContext(state, _evaluation_decision(state), None, batch))
        for value in result.payload["evaluations"]:
            checkpoint["evaluations"][value["candidate_id"]] = dict(value)
        checkpoint["tool_call_count"] += 1
        write_json(path, checkpoint)
    if not path.exists():
        write_json(path, checkpoint)
    if set(checkpoint["evaluations"]) != {candidate.id for candidate in candidates}:
        raise ValueError("Frozen pool and post-hoc evaluations differ")
    return checkpoint


def run_method(experiment: Path, case: dict, seed: int, method: str, device: str):
    directory = experiment / f"seed{seed}" / case["case_id"] / method
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    if result_path.exists():
        return read_json(result_path)
    protocol = read_json(experiment / "protocol.json")
    inputs = read_json(experiment / "parent-inputs.json")
    state = StateStore.load(experiment / "inputs" / (case["case_id"] + ".json"))
    config = replace(PlannerModelConfig.from_env(), model=protocol["model"], seed=seed,
                     temperature=1.0, top_p=1.0, timeout_seconds=300,
                     max_output_tokens=protocol["raw_llm"]["max_output_tokens"],
                     schema_strict=protocol["raw_llm"]["schema_strict"])
    progress = {"status": "PROPOSING", "method": method, "case_id": case["case_id"], "seed": seed,
                "started_at": now(), "device": device, "parent_fidelity": case["parent_fidelity"]}
    write_json(directory / "progress.json", progress)
    locked_path = directory / "locked-pool.json"
    if locked_path.exists():
        pool = read_json(locked_path)
        if pool["state_fingerprint"] != state.fingerprint():
            raise ValueError("Initial state differs from locked candidate pool")
        proposals = pool["proposals"]
        candidates = _raw_unique_candidates(state, proposals)
        metadata = pool["generation_metadata"]
    else:
        if method == "raw_llm":
            proposals, candidates, metadata = raw_proposals(state, directory, config)
        elif method == "retrieval_only":
            operations, retrieval = retrieval_operations(state, provider=ExcludedEvidenceProvider(
                Path(inputs["database"]), inputs["excluded_evidence_ids"]))
            proposals, candidates = make_proposals(state, operations, method)
            metadata = {"model_calls": 0, "retrieval": retrieval}
        elif method == "random":
            operations = random_operations(state, seed)
            proposals, candidates = make_proposals(state, operations, method)
            metadata = {"model_calls": 0}
        else:
            raise ValueError(f"Unsupported baseline: {method}")
        if len(proposals) != 100:
            raise ValueError("A baseline must record exactly 100 slots without refill")
        write_json(locked_path, {
            "locked_at": now(), "state_fingerprint": state.fingerprint(),
            "proposals": proposals, "generation_metadata": metadata,
        })
    progress.update(status="EVALUATING", pool_sha256=digest(locked_path), candidate_count=len(candidates))
    write_json(directory / "progress.json", progress)
    checkpoint = evaluate_pool(state, candidates, directory, LockedScreeningBackend(experiment, device))
    evaluations = checkpoint["evaluations"]
    counts = Counter(row["status"] for row in proposals)
    result = {
        **progress, "status": "COMPLETED", "finished_at": now(),
        "proposal_slots": len(proposals), "candidates": len(candidates),
        "valid": len(candidates), "evaluated": len(evaluations),
        "qualified": sum(value["qualified"] for value in evaluations.values()),
        "proposal_status_counts": dict(counts), "model_calls": metadata["model_calls"],
        "planner_iterations": 0,
        "tool_calls": checkpoint["tool_call_count"] + (1 if method == "retrieval_only" else 0),
        "evaluation_timing": "post_proposal_no_adaptation", "pool_sha256": digest(locked_path),
        "generation_metadata": metadata,
    }
    if result["tool_calls"] > 150:
        raise ValueError("Tool-call budget exceeded")
    write_json(result_path, result)
    write_json(directory / "progress.json", result)
    return result


def worker(experiment: Path, case_id: str, seed: int, device: str):
    inputs = read_json(experiment / "parent-inputs.json")
    case = next(case for case in inputs["cases"] if case["case_id"] == case_id)
    directory = experiment / f"seed{seed}" / case_id
    directory.mkdir(parents=True, exist_ok=True)
    previous = read_json(directory / "run-report.json", {})
    report = {"status": "RUNNING", "case_id": case_id, "seed": seed, "device": device,
              "started_at": now(), "attempt": previous.get("attempt", 0) + 1,
              "parent_fidelity": case["parent_fidelity"], "methods": {}}
    write_json(directory / "run-report.json", report)
    try:
        for method in METHODS:
            print(f"START {method} {case_id} seed{seed}", flush=True)
            result = run_method(experiment, case, seed, method, device)
            report["methods"][method] = result
            write_json(directory / "run-report.json", report)
            print(f"FINISH {method}: slots={result['proposal_slots']} candidates={result['candidates']}", flush=True)
        report.update(status="COMPLETED", proposal_slots=sum(r["proposal_slots"] for r in report["methods"].values()),
                      candidates=sum(r["candidates"] for r in report["methods"].values()))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:2500]
        report.update(status="FAILED", error=error, failure_type=failure_type(error))
        print(error, flush=True)
    finally:
        report["finished_at"] = now()
        write_json(directory / "run-report.json", report)
        write_json(directory / f"attempt-{report['attempt']}.json", report)
    return report


def baseline_status(experiment: Path):
    bundles = summarize(experiment)
    protocol = read_json(experiment / "protocol.json")
    statuses = {method: Counter() for method in METHODS}
    for seed in SEEDS:
        for case in protocol["case_ids"]:
            for method in METHODS:
                directory = experiment / f"seed{seed}" / case / method
                result = read_json(directory / "result.json")
                progress = result or read_json(directory / "progress.json", {"status": "PENDING"})
                statuses[method][progress["status"]] += 1
    result = {"updated_at": now(), "case_seed_bundles": bundles["status_counts"],
              "required_baseline_runs": 99, "methods": {k: dict(v) for k, v in statuses.items()}}
    write_json(experiment / "baseline-status.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "worker", "status", "report"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--parallel", type=int, default=11)
    parser.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    parser.add_argument("--case")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    experiment = args.output_root.resolve()
    if args.command == "worker":
        report = worker(experiment, args.case, args.seed, args.device)
        raise SystemExit(0 if report["status"] == "COMPLETED" else 1)
    if args.command == "status":
        print(json.dumps(baseline_status(experiment), indent=2))
        return
    if args.command == "report":
        from experiments.extra11.baseline_report import build_report
        print(json.dumps(build_report(experiment), indent=2))
        return
    if not 1 <= args.parallel <= 11:
        parser.error("--parallel must be in 1..11")
    experiment.mkdir(parents=True, exist_ok=True)
    with (experiment / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze_protocol(args.source.resolve(), experiment)
        if args.command == "run":
            signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
            run_batch(experiment, args.parallel, args.devices, worker_module="experiments.extra11.baselines")
            from experiments.extra11.baseline_report import build_report
            build_report(experiment)
        print(json.dumps(baseline_status(experiment), indent=2))


if __name__ == "__main__":
    main()
