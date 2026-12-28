"""Run and summarize the matched, full-budget open-model planner experiment."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from generation.combiner import normalize_operations, operation_semantic_fingerprint
from generation.validator import GenerationRuleValidator
from single_agent.executor import AgentExecutor
from single_agent.exp6_pilot import AuditedPlannerClient, MODELS, ROOT, SOURCES, write_json
from single_agent.hybrid import HybridPlanner
from single_agent.model_client import PlannerModelConfig
from single_agent.planner import PlannerConfig
from single_agent.policy import PolicyController
from single_agent.reasoner import LLMReasoner, LLMReasonerConfig
from single_agent.reviewer_repro_setup import prepare
from single_agent.case_recall import load_manifest
from single_agent.state import StateStore
from single_agent.tools.jiayifilter import pair_effect_direction


SEEDS = (42, 43, 44)
OUTPUT_ROOT = ROOT / "outputs" / "model_comparison" / "formal_50x150_v4"
QWEN35_MODELS = ("Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B")
QWEN35_CASES = ("C2", "C3", "C4", "C5", "C6", "C8", "C10")
DEEPSEEK_V4_MODELS = ("deepseek-ai/DeepSeek-V4-Pro", "deepseek-ai/DeepSeek-V4-Flash")
BENCHMARK_SOURCES = {
    **SOURCES,
    "C3": "case3_melittin_state.json",
    "C4": "case4_cecropin_a_cec_0_state.json",
    "C6": "case6_melittin_state.json",
    "C10": "case10_buft_state.json",
}
QWEN35_OUTPUT_ROOT = ROOT / "outputs" / "model_comparison" / "qwen35_50x150_seed42_44"
DEEPSEEK_V4_OUTPUT_ROOT = ROOT / "outputs" / "model_comparison" / "deepseek_v4_50x150_seed42_44"
POLICY_CONFIG = PlannerConfig(
    diversity_threshold=0.30, max_uncertainty=1.0, stagnation_limit=50,
    generate_budget=20, refine_budget=20, diversify_budget=20,
)


class AuditedHybridPlanner(HybridPlanner):
    def plan(self, state):
        client = self.reasoner.model_client
        client.state = state
        client.policy = self.policy(state)
        return super().plan(state)


def run_directory(root: Path, model: str, case: str, seed: int) -> Path:
    return root / f"{case}_seed{seed}_{model.replace('/', '_')}"


def run_one(
    root: Path,
    model: str,
    case: str,
    seed: int,
    *,
    normalize_payload_aliases: bool = False,
) -> dict[str, Any]:
    output = run_directory(root, model, case, seed)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing experiment: {output}")
    output.mkdir(mode=0o700, parents=True)
    os.environ.update({
        "AMP_PLANNER_MODEL": model, "AMP_PLANNER_SEED": str(seed),
        "AMP_PLANNER_TEMPERATURE": "1.0", "AMP_PLANNER_TOP_P": "1.0",
    })
    source = ROOT / "single_agent" / "examples" / BENCHMARK_SOURCES[case]
    info = prepare(case, source, output / "initial-state.json", seed)
    timeout_seconds = int(os.environ.get("AMP_EXP6_PLANNER_TIMEOUT_SECONDS", "120"))
    config = replace(
        PlannerModelConfig.from_env(), timeout_seconds=timeout_seconds, schema_strict=True,
        enable_thinking=False if model.startswith("Qwen/") else None,
    )
    request_slots = int(os.environ.get("AMP_EXP6_REQUEST_SLOTS", "0"))
    request_interval_seconds = float(
        os.environ.get("AMP_EXP6_REQUEST_INTERVAL_SECONDS", "0")
    )
    http_retry_limit = int(os.environ.get("AMP_EXP6_HTTP_RETRY_LIMIT", "0"))
    timeout_retry_limit = int(os.environ.get("AMP_EXP6_TIMEOUT_RETRY_LIMIT", "0"))
    alias_version = os.environ.get("AMP_EXP6_QWEN_ALIAS_VERSION", "v1")
    if config.transport != "direct" or not config.api_key:
        raise ValueError("benchmark requires direct transport and an API key")
    client = AuditedPlannerClient(
        config, output / "model-calls.json", recover_json_preamble=True,
        normalize_payload_aliases=normalize_payload_aliases,
        alias_version=alias_version,
        request_slot_dir=(
            root / ".planner_request_slots"
            if request_slots or request_interval_seconds else None
        ),
        request_slots=request_slots,
        request_interval_seconds=request_interval_seconds,
        http_retry_limit=http_retry_limit,
        timeout_retry_limit=timeout_retry_limit,
    )
    planner = AuditedHybridPlanner(
        LLMReasoner(client, config=LLMReasonerConfig(
            schema_hint=True, policy_hint=True, max_attempts=3,
        )),
        policy_controller=PolicyController(POLICY_CONFIG),
    )
    state = StateStore.load(output / "initial-state.json")
    report: dict[str, Any] = {
        "status": "STARTED", "model": model, "case": case, "seed": seed,
        "config": info, "temperature": config.temperature, "top_p": config.top_p,
        "schema_strict": config.schema_strict, "schema_hint": True, "policy_hint": True,
        "payload_normalization": (
            f"qwen_field_aliases_{alias_version}" if normalize_payload_aliases else "disabled"
        ),
        "recover_json_preamble": True, "max_planner_attempts": 3,
        "enable_thinking": config.enable_thinking,
        "sampling": {
            "seed": config.seed,
            "temperature": config.temperature,
            "top_p": config.top_p,
        },
        "evaluator_device": os.environ.get("AMP_JIAYIFILTER_DEVICE", "auto"),
        "max_output_tokens": config.max_output_tokens,
        "timeout_seconds": config.timeout_seconds,
        "stream": config.stream,
        "max_concurrent_planner_requests": request_slots or None,
        "planner_request_interval_seconds": request_interval_seconds or None,
        "http_retry_limit": http_retry_limit,
        "timeout_retry_limit": timeout_retry_limit,
        "request_control_protocol": (
            "shared_flock_slots_v1" if request_slots else "unlimited"
        ),
        "candidate_target": 100, "max_steps": 50, "max_tool_calls": 150,
        "protocol": "full_budget_no_post_budget_fill",
    }
    write_json(output / "run-report.json", report)
    try:
        result = AgentExecutor().run(
            state, planner, max_steps=50, candidate_target=100,
            checkpoint_path=output / "final-state.json",
        )
        if not (output / "final-state.json").exists():
            StateStore.save(output / "final-state.json", result.state)
        report.update({
            "status": "COMPLETED", "step_count": len(result.steps),
            "stop_reason": (
                "CANDIDATE_TARGET_REACHED" if result.candidate_target_reached else
                planner.policy(result.state).terminal_reason if result.terminal else
                "PLANNER_STEP_LIMIT_REACHED"
            ),
            "final_state_fingerprint": result.state.fingerprint(),
        })
    except Exception as exc:
        report.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"[:1500]})
    finally:
        report["model_calls"] = len(client.records)
        report["invalid_or_error_calls"] = sum(
            item["status"] != "VALID" for item in client.records
        )
        report["raw_schema_invalid_calls"] = sum(
            bool(item.get("raw_schema_issues")) for item in client.records
        )
        report["normalization_calls"] = sum(
            bool(item.get("normalization_changes")) for item in client.records
        )
        report["http_retry_count"] = sum(
            len(item.get("http_retry_errors", [])) for item in client.records
        )
        report["timeout_retry_count"] = sum(
            len(item.get("timeout_retry_errors", [])) for item in client.records
        )
        report["response_models"] = sorted({
            item["response_model"] for item in client.records if item.get("response_model")
        })
        report["recovered_json_preamble_calls"] = sum(
            bool(item.get("transport_recovery")) for item in client.records
        )
        write_json(output / "run-report.json", report)
    return report


def _mean_sd(rows: list[dict[str, Any]], key: str) -> dict[str, float | int | None]:
    values = [float(row[key]) for row in rows]
    return {
        "n": len(values), "mean": statistics.fmean(values) if values else None,
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
    }


def classify_failure(error: str | None) -> str:
    if error and "planner HTTP 402:" in error:
        return "BLOCKED_CREDIT"
    if error and any(f"planner HTTP {code}:" in error for code in (429, 500, 502, 503, 504)):
        return "PROVIDER_OVERLOAD"
    if error and "read operation timed out" in error:
        return "TRANSPORT_TIMEOUT"
    if error and "schema validation failed" in error:
        return "SCHEMA_REJECTION"
    if error and (
        "no valid policy-compliant decision" in error
        or "generation regions cannot both include and exclude" in error
    ):
        return "POLICY_REJECTION"
    return "OTHER_FAILURE"


def historical_reference(
    cases: tuple[str, ...] = tuple(SOURCES), seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    path = ROOT / "outputs/reviewer_experiments/reproducibility/all_runs_raw.json"
    if not path.is_file():
        return {"status": "unavailable", "source": str(path)}
    runs = json.loads(path.read_text(encoding="utf-8"))
    per_case = {}
    for case in cases:
        available = [
            {"generated": int(row["generated"]),
             "exact_recall": int(row["exact_recall"]),
             "full_recall_at_20": int(row["full_recall_at_20"])}
            for row in runs if row.get("case_id") == case and row.get("status") == "analyzed"
            and row.get("seed") in seeds
        ]
        per_case[case] = {
            "n": len(available), "required": len(seeds),
            **{key: _mean_sd(available, key) for key in (
                "generated", "exact_recall", "full_recall_at_20",
            )},
        }
    return {
        "status": "historical_unmatched_reference",
        "source": str(path), "model_alias": "gpt-5.6-sol",
        "per_case": per_case,
        "limitation": "Historical closed-model prompts and model-version evidence differ; "
                      "do not interpret as a matched causal comparison.",
    }


def summarize(
    root: Path,
    *,
    recovery_root: Path | None = None,
    recovery_mode: str = "credit",
    output_dir: Path | None = None,
    models: tuple[str, ...] = MODELS,
    cases: tuple[str, ...] = tuple(SOURCES),
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in SEEDS for seed in seeds):
        raise ValueError("seeds must be a nonempty subset of the benchmark seeds")
    recovery_failures = {
        "credit": ("BLOCKED_CREDIT",),
        "provider-overload": ("PROVIDER_OVERLOAD",),
        "schema": ("SCHEMA_REJECTION",),
        "provider-overload-and-schema": ("PROVIDER_OVERLOAD", "SCHEMA_REJECTION"),
    }.get(recovery_mode)
    if recovery_failures is None:
        raise ValueError("invalid recovery_mode")
    manifest = {item["case_id"]: item for item in load_manifest()["cases"]}
    rows: list[dict[str, Any]] = []
    types: dict[str, Counter[str]] = {model: Counter() for model in models}
    for model in models:
        for case in cases:
            benchmark_case = manifest[case]
            expected = operation_semantic_fingerprint(normalize_operations(
                GenerationRuleValidator(), benchmark_case["parent_sequence"],
                benchmark_case["expected_operations"], min_operations=1,
                max_operations=len(benchmark_case["expected_operations"]),
            ))
            for seed in seeds:
                folder = run_directory(root, model, case, seed)
                previous_attempt = None
                if recovery_root is not None:
                    base_report_path = folder / "run-report.json"
                    recovery_folder = run_directory(recovery_root, model, case, seed)
                    recovery_report_path = recovery_folder / "run-report.json"
                    if base_report_path.is_file() and recovery_report_path.is_file():
                        base_report = json.loads(base_report_path.read_text(encoding="utf-8"))
                        if (base_report.get("status") == "FAILED" and
                                classify_failure(base_report.get("error")) in recovery_failures):
                            previous_attempt = {
                                "status": classify_failure(base_report.get("error")),
                                "output": str(folder),
                            }
                            folder = recovery_folder
                report_path = folder / "run-report.json"
                row: dict[str, Any] = {
                    "model": model, "case": case, "seed": seed,
                    "status": "MISSING", "output": str(folder),
                }
                if previous_attempt is not None:
                    row["previous_attempt"] = previous_attempt
                if report_path.exists():
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    row.update({key: report.get(key) for key in (
                        "status", "stop_reason", "model_calls", "invalid_or_error_calls",
                        "raw_schema_invalid_calls", "normalization_calls", "payload_normalization",
                        "response_models", "error", "step_count", "stream",
                        "recovered_json_preamble_calls",
                        "max_concurrent_planner_requests", "http_retry_limit", "http_retry_count",
                        "timeout_retry_limit", "timeout_retry_count",
                        "planner_request_interval_seconds",
                    )})
                    if row["status"] == "FAILED":
                        row["failure_type"] = classify_failure(row.get("error"))
                        if row["failure_type"] == "BLOCKED_CREDIT":
                            row["status"] = "BLOCKED_CREDIT"
                    state_path = folder / "final-state.json"
                    if row["status"] == "COMPLETED" and state_path.exists():
                        state = StateStore.load(state_path)
                        if report.get("final_state_fingerprint") != state.fingerprint():
                            row["status"] = "INVALID_CHECKPOINT"
                            rows.append(row)
                            continue
                        candidates = state.candidates.candidates
                        unique_valid = [c for c in candidates if c.constraint_check.passed]
                        evaluated = [c for c in unique_valid if c.external_evaluation is not None]
                        ranked = sorted(
                            (c for c in evaluated if c.objective_delta is not None),
                            key=lambda c: (-float(c.objective_delta), c.id),
                        )
                        strict_improve = [
                            c for c in evaluated
                            if pair_effect_direction(c.external_evaluation.secondary_scores) == "improve"
                        ]
                        exact = lambda c: operation_semantic_fingerprint(c.operations) == expected
                        rank = next((i for i, candidate in enumerate(ranked, 1) if exact(candidate)), None)
                        qualified = [c for c in ranked if c.external_evaluation.qualified]
                        gated_rank = next((i for i, candidate in enumerate(qualified, 1) if exact(candidate)), None)
                        for candidate in candidates:
                            types[model].update({op["type"] for op in candidate.operations})
                        policy = PolicyController(POLICY_CONFIG).evaluate(state)
                        row.update({
                            "generated": len(candidates), "valid": len(unique_valid),
                            "evaluated": len(evaluated), "qualified": sum(
                                bool(c.external_evaluation.qualified) for c in evaluated
                            ),
                            "unique_valid_yield": len(unique_valid) / 100,
                            "valid_yield_per_100_slots": len(unique_valid) / 100,
                            "strict_improve_count": len(strict_improve),
                            "strict_improve_yield": len(strict_improve) / 100,
                            "exact_recall": int(any(exact(c) for c in candidates)),
                            "full_rank": rank, "post_gate_rank": gated_rank,
                            "full_recall_at_20": int(rank is not None and rank <= 20),
                            "post_gate_recall_at_20": int(gated_rank is not None and gated_rank <= 20),
                            "full_recall_at_50": int(rank is not None and rank <= 50),
                            "remaining_iterations": state.search.budget.remaining_iterations,
                            "remaining_tool_calls": state.search.budget.tool_calls_remaining,
                            "proposal_slots_consumed": policy.dynamic_budget_allocation.get("consumed_slots"),
                        })
                    elif row["status"] == "COMPLETED":
                        row["status"] = "MISSING_CHECKPOINT"
                rows.append(row)
    groups: dict[str, Any] = {}
    for model in models:
        per_case: dict[str, Any] = {}
        for case in cases:
            completed = [row for row in rows if row["model"] == model and
                         row["case"] == case and row["status"] == "COMPLETED"]
            per_case[case] = {
                "completed": len(completed), "required": len(seeds),
                "failed": sum(row["model"] == model and row["case"] == case and
                              row["status"] == "FAILED" for row in rows),
                "blocked_credit": sum(row["model"] == model and row["case"] == case and
                                      row["status"] == "BLOCKED_CREDIT" for row in rows),
                **{key: _mean_sd(completed, key) for key in (
                    "generated", "unique_valid_yield", "strict_improve_yield",
                    "post_gate_recall_at_20", "exact_recall", "full_recall_at_20",
                    "full_recall_at_50", "model_calls",
                )},
            }
        groups[model] = {
            "per_case": per_case,
            "completed": sum(row["model"] == model and row["status"] == "COMPLETED" for row in rows),
            "required": len(cases) * len(seeds),
            "completion_rate": sum(
                row["model"] == model and row["status"] == "COMPLETED" for row in rows
            ) / (len(cases) * len(seeds)),
            **{key: _mean_sd(
                [row for row in rows if row["model"] == model and row["status"] == "COMPLETED"], key
            ) for key in (
                "unique_valid_yield", "strict_improve_yield", "post_gate_recall_at_20",
            )},
            "model_or_transport_failures": sum(
                row["model"] == model and row["status"] == "FAILED" for row in rows
            ),
            "blocked_credit": sum(
                row["model"] == model and row["status"] == "BLOCKED_CREDIT" for row in rows
            ),
            "modification_type_counts": dict(types[model].most_common()),
        }
    result = {
        "status": "complete" if all(row["status"] == "COMPLETED" for row in rows) else "incomplete",
        "completed": sum(row["status"] == "COMPLETED" for row in rows),
        "completion_rate": sum(row["status"] == "COMPLETED" for row in rows) / len(rows),
        "blocked_credit": sum(row["status"] == "BLOCKED_CREDIT" for row in rows),
        "model_or_transport_failures": sum(row["status"] == "FAILED" for row in rows),
        "required": len(models) * len(cases) * len(seeds),
        "seeds": list(seeds), "cases": list(cases), "models": list(models),
        "metrics": {
            "completion_rate": "completed case-model-seed runs / planned runs",
            "unique_valid_yield": "constraint-valid unique candidates / 100 proposal slots",
            "strict_improve_yield": "pair-head argmax improve among valid unique candidates / 100 slots",
            "post_gate_recall_at_20": "exact literature edit in top 20 after pair-argmax improve gate",
        },
        "methods": groups, "runs": rows,
        "payload_normalization_protocols": sorted({
            row["payload_normalization"] for row in rows
            if row.get("payload_normalization")
        }),
        "historical_reference": historical_reference(cases, seeds),
        "limitations": [
            "A single seed cannot estimate seed sensitivity or same-seed determinism."
            if len(seeds) == 1 else "42/43/44 estimate seed sensitivity, not same-seed determinism.",
            "Model-specific schema hint and Qwen thinking setting differ from historical closed-model runs.",
            "Only the planner uses the model; candidate enumeration, evaluator and feedback remain local.",
            "Scores and qualifications are frozen-model predictions, not measured MIC outcomes.",
            "Provider response aliases do not establish immutable weight versions.",
            "Different architectures and sizes do not identify a causal model-size effect.",
            "Qwen field-alias normalization is a versioned Planner-interface adapter; raw and normalized payloads are retained.",
            "HTTP 402 account-credit failures are not evidence about model quality; exclude them "
            "and report how many planned runs lack a valid result.",
        ],
    }
    if recovery_root is not None:
        replaced = [
            {"model": row["model"], "case": row["case"], "seed": row["seed"],
             "previous_attempt": row["previous_attempt"], "recovery_output": row["output"],
             "status": row["status"]}
            for row in rows if row.get("previous_attempt") is not None
        ]
        result["recovery"] = {
            "base_root": str(root), "recovery_root": str(recovery_root),
            "recovery_mode": recovery_mode,
            "replaced_runs": replaced,
            "note": f"Only cells whose base attempt classified as one of {recovery_failures} are replaced; "
                    "all other base outcomes remain unchanged.",
        }
        if recovery_mode == "credit":
            result["recovery"]["replaced_credit_blocked_runs"] = replaced
        elif recovery_mode == "provider-overload":
            result["recovery"]["replaced_provider_overload_runs"] = replaced
    destination = output_dir or root.parent
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "model_performance.json", result)
    with (destination / "per_case_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "model", "case", "seed", "status", "stop_reason", "generated", "valid",
            "stream",
            "evaluated", "qualified", "valid_yield_per_100_slots", "exact_recall",
            "unique_valid_yield", "strict_improve_count", "strict_improve_yield",
            "full_rank", "post_gate_rank", "full_recall_at_20", "post_gate_recall_at_20",
            "full_recall_at_50",
            "model_calls", "invalid_or_error_calls", "remaining_iterations",
            "raw_schema_invalid_calls", "normalization_calls", "payload_normalization",
            "max_concurrent_planner_requests", "http_retry_limit", "http_retry_count",
            "timeout_retry_limit", "timeout_retry_count",
            "planner_request_interval_seconds",
            "remaining_tool_calls", "proposal_slots_consumed", "failure_type",
            "recovered_json_preamble_calls", "output", "error",
            "previous_attempt_output",
        ))
        writer.writeheader()
        for row in rows:
            csv_row = {key: row.get(key) for key in writer.fieldnames}
            csv_row["previous_attempt_output"] = (row.get("previous_attempt") or {}).get("output")
            writer.writerow(csv_row)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--case", choices=tuple(BENCHMARK_SOURCES), required=True)
    run.add_argument("--model", choices=tuple(dict.fromkeys((*MODELS, *QWEN35_MODELS, *DEEPSEEK_V4_MODELS))), required=True)
    run.add_argument("--seed", type=int, choices=SEEDS, required=True)
    run.add_argument("--normalize-payload-aliases", action="store_true")
    summary = sub.add_parser("summarize")
    summary.add_argument("--recovery-root", type=Path)
    summary.add_argument(
        "--recovery-mode",
        choices=("credit", "provider-overload", "schema", "provider-overload-and-schema"),
        default="credit",
    )
    summary.add_argument("--output-dir", type=Path)
    summary.add_argument("--profile", choices=("legacy", "qwen35", "deepseek-v4"), default="legacy")
    summary.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    qwen35_profile = (
        args.command == "summarize" and args.profile == "qwen35"
    ) or (
        args.command == "run" and args.model in QWEN35_MODELS
    )
    deepseek_profile = (
        args.command == "summarize" and args.profile == "deepseek-v4"
    ) or (
        args.command == "run" and args.model in DEEPSEEK_V4_MODELS
    )
    output_root = args.output_root or (
        QWEN35_OUTPUT_ROOT if qwen35_profile else
        DEEPSEEK_V4_OUTPUT_ROOT if deepseek_profile else OUTPUT_ROOT
    )
    if args.command == "run":
        result = run_one(
            output_root, args.model, args.case, args.seed,
            normalize_payload_aliases=args.normalize_payload_aliases,
        )
        print(json.dumps({key: result.get(key) for key in (
            "model", "case", "seed", "status", "stop_reason", "model_calls", "error",
        )}, ensure_ascii=False), flush=True)
        if result["status"] != "COMPLETED":
            raise SystemExit(1)
    else:
        result = summarize(
            output_root, recovery_root=args.recovery_root, recovery_mode=args.recovery_mode,
            output_dir=args.output_dir,
            models=(
                QWEN35_MODELS if args.profile == "qwen35" else
                DEEPSEEK_V4_MODELS if args.profile == "deepseek-v4" else MODELS
            ),
            cases=QWEN35_CASES if args.profile in ("qwen35", "deepseek-v4") else tuple(SOURCES),
            seeds=tuple(args.seeds),
        )
        print(json.dumps({key: result[key] for key in ("status", "completed", "required")}), flush=True)


if __name__ == "__main__":
    main()
