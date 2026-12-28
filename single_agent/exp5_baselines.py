"""Answer-isolated retrieval and random policies for the Exp-5 comparison."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from generation.combiner import operation_semantic_fingerprint
from single_agent.case_recall import load_manifest, state_filename
from single_agent.modification_space import compile_generation_constraints, enumerate_operations
from single_agent.planner import EditStrategy
from single_agent.proposal_benchmark import (
    PROPOSAL_TARGET,
    _build_method_result,
    _candidate_from_operations,
    _evaluate_raw_candidates,
    _evaluation_decision,
    _write_json_atomic,
)
from single_agent.state import StateStore
from single_agent.tools.amp import MatchedPairKnowledgeTool, ToolContext


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "llm_contribution"
METHODS = ("retrieval_only", "random")
SEEDS = (42, 43, 44)
CASE_IDS = ("C2", "C3", "C4", "C5", "C6", "C8", "C9", "C10")


def case_state(case: Mapping[str, Any]):
    return StateStore.load(ROOT / "single_agent" / "examples" / state_filename(case))


def legal_operations(state: Any) -> dict[str, list[dict[str, Any]]]:
    strategy = EditStrategy(edit_types=state.task.hard_constraints.allowed_edit_types)
    constraints = compile_generation_constraints(state, strategy)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for operation in enumerate_operations(constraints):
        grouped[str(operation["type"])].append(operation)
    return dict(grouped)


def retrieval_operations(state: Any, *, provider: Any | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Take the first ten retrieved examples per applicable type without adaptation."""
    decision = _evaluation_decision(state)
    result = MatchedPairKnowledgeTool(provider=provider).run(ToolContext(state, decision))
    bundles = result.payload["bundles"]
    per_type = [
        [dict(example["historical_operation"]) for example in bundles[kind]["examples"][:10]]
        for kind in bundles
    ]
    # Round-robin preserves the retriever's order within each type and avoids
    # letting catalog order alone determine early recall cutoffs.
    operations = [item for rank in range(10) for group in per_type for item in group[rank:rank + 1]]
    return operations[:PROPOSAL_TARGET], {
        "retrieval_tool_calls": 1,
        "knowledge_version": result.payload.get("knowledge_version"),
        "example_counts": {key: len(value["examples"][:10]) for key, value in bundles.items()},
        "bundle_hashes": {key: value["bundle_hash"] for key, value in bundles.items()},
    }


def random_operations(state: Any, seed: int) -> list[list[dict[str, Any]]]:
    """Uniform type/parameter sampling, including legal multi-edit attempts."""
    grouped = legal_operations(state)
    if not grouped:
        return []
    rng = random.Random(seed)
    types = tuple(grouped)
    return [
        [dict(rng.choice(grouped[rng.choice(types)])) for _ in range(
            rng.randint(1, state.task.hard_constraints.max_edits)
        )]
        for _ in range(PROPOSAL_TARGET)
    ]


def make_proposals(state: Any, operations: Sequence[Mapping[str, Any]], method: str):
    proposals: list[dict[str, Any]] = []
    candidates = []
    seen: set[str] = set()
    for index in range(PROPOSAL_TARGET):
        source = operations[index] if index < len(operations) else None
        raw = [dict(item) for item in source] if isinstance(source, list) else (
            [dict(source)] if source is not None else None
        )
        item: dict[str, Any] = {
            "proposal_index": index + 1,
            "raw_operations": raw,
            "normalized_operations": None,
            "operation_signature": None,
            "candidate_id": None,
            "status": "NO_CANDIDATE" if raw is None else "INVALID",
            "error": "NO_RETRIEVED_OPERATION" if raw is None else None,
        }
        if raw is not None:
            try:
                candidate = _candidate_from_operations(state, raw, hypothesis_id=method.upper())
            except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                item["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
            else:
                candidate = replace(
                    candidate,
                    rationale=f"Exp-5 {method} proposal without LLM planning.",
                    tool_predictions={**candidate.tool_predictions, "generator": f"exp5_{method}_v1"},
                )
                signature = operation_semantic_fingerprint(candidate.operations)
                item.update(
                    normalized_operations=[dict(op) for op in candidate.operations],
                    operation_signature=signature,
                    candidate_id=candidate.id,
                    status="VALID_DUPLICATE" if signature in seen else "VALID_UNIQUE",
                )
                if signature not in seen:
                    candidates.append(candidate)
                    seen.add(signature)
        proposals.append(item)
    return proposals, tuple(candidates)


def _directions(evaluations: Mapping[str, Mapping[str, Any]], ids: set[str]) -> int:
    return sum(
        value.get("effect_direction") == "improve" and candidate_id in ids
        for candidate_id, value in evaluations.items()
    )


def proposal_diversity(proposals: Sequence[Mapping[str, Any]]) -> float:
    """Mean Jaccard distance over valid unique operation sets (executor convention)."""
    signatures = [
        frozenset(json.dumps(op, sort_keys=True, separators=(",", ":")) for op in item["normalized_operations"])
        for item in proposals if item["status"] == "VALID_UNIQUE"
    ]
    if len(signatures) < 2:
        return 0.0
    distances = [
        1 - len(left & right) / len(left | right)
        for index, left in enumerate(signatures) for right in signatures[index + 1:]
    ]
    return statistics.fmean(distances)


def run_case(case: Mapping[str, Any], method: str, seed: int, output: Path, *, provider: Any | None = None) -> dict[str, Any]:
    if method not in METHODS or seed not in SEEDS or case["case_id"] not in CASE_IDS:
        raise ValueError("unsupported Exp-5 method, seed or case")
    directory = output / f"seed{seed}" / str(case["case_id"]) / method
    path = directory / "result.json"
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["method"] != method or result["extra"]["seed"] != seed:
            raise ValueError(f"incompatible checkpoint: {path}")
        return result
    state = case_state(case)
    progress_path = directory / "proposals.json"
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("seed") != seed or progress.get("method") != method:
            raise ValueError(f"incompatible checkpoint: {progress_path}")
        operations = progress["operations"]
        retrieval = progress["retrieval"]
    else:
        operations, retrieval = (
            retrieval_operations(state, provider=provider) if method == "retrieval_only"
            else (random_operations(state, seed), {"retrieval_tool_calls": 0})
        )
        _write_json_atomic(progress_path, {
            "seed": seed, "method": method, "operations": operations, "retrieval": retrieval,
            "state_fingerprint": state.fingerprint(),
        })
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    if progress["state_fingerprint"] != state.fingerprint():
        raise ValueError(f"source state changed since checkpoint: {progress_path}")
    proposals, candidates = make_proposals(state, operations, method)
    evaluations, eval_calls = _evaluate_raw_candidates(state, candidates, directory / "evaluations.json")
    result = _build_method_result(
        case, method=method, proposals=proposals, candidates=candidates,
        evaluations=evaluations, model_records=(),
        tool_call_count=int(retrieval["retrieval_tool_calls"]) + eval_calls,
        extra={
            "seed": seed, "retrieval": retrieval, "evaluation_timing": "post_proposal_no_adaptation",
            "candidate_provenance": f"exp5_{method}_v1",
            "planner_iterations": 0, "max_iterations": 50, "tool_call_budget": 150,
            "source_state_max_iterations": state.search.budget.max_iterations,
            "source_state_tool_call_budget": state.search.budget.tool_calls_remaining,
            "proposal_accounting": "100_FIXED_SLOTS_WITHOUT_REFILL",
        },
    )
    ids = {candidate.id for candidate in candidates}
    result["metrics"] = {
        "predicted_improve_count": _directions(evaluations, ids),
        "evaluated_count": len(ids & evaluations.keys()),
        "unique_types": len({op["type"] for candidate in candidates for op in candidate.operations}),
        "type_counts": dict(sorted(Counter(
            op["type"] for candidate in candidates for op in candidate.operations
        ).items())),
    }
    _write_json_atomic(path, result)
    return result


def summarize(output: Path) -> dict[str, Any]:
    cases = {item["case_id"]: item for item in load_manifest()["cases"] if item["case_id"] in CASE_IDS}
    rows = []
    diversity: dict[str, Any] = {}
    missing = []
    for seed in SEEDS:
        for case_id, case in cases.items():
            for method in METHODS:
                path = output / f"seed{seed}" / case_id / method / "result.json"
                result = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
                if result is None:
                    missing.append(f"{case_id}:seed{seed}:{method}")
                    continue
                if result["extra"].get("planner_iterations") == 5:
                    # Early Exp-5 checkpoints called five proposal batches planner
                    # iterations; this metadata correction leaves proposals and scores intact.
                    result["extra"]["proposal_batches"] = 5
                    result["extra"]["planner_iterations"] = 0
                    result["extra"]["source_state_max_iterations"] = 20
                    result["extra"]["source_state_tool_call_budget"] = 60
                result["extra"]["candidate_provenance"] = f"exp5_{method}_v1"
                _write_json_atomic(path, result)
                if result["resource_usage"]["model_call_count"] != 0 or result["resource_usage"]["tool_call_count"] > 150:
                    raise ValueError(f"no-LLM budget violation: {path}")
                metrics = result["metrics"]
                row = {
                    "case_id": case_id, "seed": seed, "method": method,
                    "proposal_slots": result["proposal_count"],
                    "valid_unique": result["unique_valid_candidate_count"],
                    "predicted_improve": metrics["predicted_improve_count"],
                    "evaluated": metrics["evaluated_count"],
                    "manifest_edit_at_100": int(bool(result["target"]["first_proposal_index"] and
                                                     result["target"]["first_proposal_index"] <= 100)),
                    "manifest_edit_at_25": int(bool(result["recall"]["recall_at_25"])),
                    "unique_types": metrics["unique_types"],
                    "operation_jaccard": proposal_diversity(result["proposals"]),
                    "unfilled": result["unfilled_proposal_count"],
                    "duplicates": result["duplicate_proposal_count"],
                    "invalid": result["invalid_proposal_count"],
                }
                rows.append(row)
                diversity[f"{case_id}:seed{seed}:{method}"] = {
                    "type_counts": metrics["type_counts"],
                    "unique_types": metrics["unique_types"],
                    "mean_operation_set_jaccard_distance": row["operation_jaccard"],
                }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_case_breakdown.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["case_id", "seed", "method"])
        writer.writeheader()
        writer.writerows(rows)
    aggregate = {}
    per_case = {}
    for case_id in cases:
        per_case[case_id] = {}
        for method in METHODS:
            selected = [row for row in rows if row["case_id"] == case_id and row["method"] == method]
            per_case[case_id][method] = {"seeds": [row["seed"] for row in selected]}
            for key in ("valid_unique", "predicted_improve", "manifest_edit_at_100", "unique_types", "operation_jaccard"):
                values = [row[key] for row in selected]
                per_case[case_id][method][f"{key}_mean"] = statistics.fmean(values) if values else None
                per_case[case_id][method][f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else None
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        aggregate[method] = {"runs": len(selected)}
        for key in ("valid_unique", "predicted_improve", "manifest_edit_at_100", "unique_types", "operation_jaccard"):
            values = [row[key] for row in selected]
            aggregate[method][f"{key}_mean"] = statistics.fmean(values) if values else None
            aggregate[method][f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else None
    summary = {
        "protocol": "exp5_fixed_100_slots_42_43_44_v1", "case_ids": list(cases),
        "seeds": list(SEEDS), "missing_runs": missing, "aggregate": aggregate,
        "per_case": per_case,
        "limitations": [
            "Outcomes are frozen evaluator predictions, not measured MIC.",
            "Retrieval uses direct historical operations only; no position or parameter transfer, no refill.",
            "Non-LLM policies receive post-proposal evaluation but do not adapt to feedback; LLM runs use in-loop feedback.",
            "Only non-LLM arms are run here; no new paired LLM arm or causal LLM contribution estimate.",
            "Three different seeds measure seed sensitivity, not fixed-seed determinism; retrieval is deterministic.",
            "Source case states retain historical 20/60 budget fields; direct no-LLM selection uses zero planner iterations and <=150 actual tool calls.",
            "Manifest-edit recall is not exact literature-structure recall (especially C4/C9); the historical knowledge may also overlap these cases.",
            "Frozen encoder predictions may depend on batch composition; evaluation batch size is 20.",
        ],
    }
    _write_json_atomic(output / "method_comparison.json", summary)
    _write_json_atomic(output / "diversity_analysis.json", diversity)
    _plot(output, aggregate)
    return summary


def _plot(output: Path, aggregate: Mapping[str, Mapping[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [item for item in METHODS if aggregate[item]["runs"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = list(range(len(labels)))
    ax.bar([v - .18 for v in x], [aggregate[m]["valid_unique_mean"] for m in labels],
           width=.36, label="Valid unique / 100 slots", color="#317a70")
    ax.bar([v + .18 for v in x], [aggregate[m]["predicted_improve_mean"] for m in labels],
           width=.36, label="Predicted improve / 100 slots", color="#bf7342")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean count per case-run")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "ablation_plot.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        for seed in SEEDS:
            for case in load_manifest()["cases"]:
                if case["case_id"] not in CASE_IDS:
                    continue
                for method in METHODS:
                    result = run_case(case, method, seed, args.output)
                    print(f"{case['case_id']} seed{seed} {method}: {result['unique_valid_candidate_count']} unique", flush=True)
    print(json.dumps(summarize(args.output)["aggregate"], indent=2))


if __name__ == "__main__":
    main()
