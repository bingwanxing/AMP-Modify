"""Offline, three-seed C7 neutral-objective audit of persisted search results.

This script never launches inference or changes search inputs. It accepts a separate
reproducibility root to keep neutral runs apart from legacy improve/worsen pools.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from single_agent.case_recall import DEFAULT_MANIFEST, load_manifest
from single_agent.reviewer_experiments import _fingerprint, _pair_direction, write_json


RUNS = ("run1", "run2", "run3")
CASE_FOLDER = "single_agent_case7_100"
PROBABILITIES = ("improve", "neutral", "worsen")


def _read_json(path: Path, missing: list[str], invalid: list[str]) -> dict[str, Any] | None:
    if not path.is_file() or not path.stat().st_size:
        missing.append(str(path))
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        invalid.append(str(path))
        return None
    if not isinstance(data, dict):
        invalid.append(str(path))
        return None
    return data


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if number == number and abs(number) != float("inf") else None


def _score(candidate: dict[str, Any], direction: str) -> float | None:
    evaluation = candidate.get("external_evaluation")
    if not isinstance(evaluation, dict):
        return None
    scores = evaluation.get("secondary_scores")
    return _number(scores.get(f"pair_{direction}_probability")) if isinstance(scores, dict) else None


def _probability_summary(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    values = [_score(candidate, "improve") for candidate in candidates]
    observed = [value for value in values if value is not None]
    return {"candidate_count": len(candidates), "available_p_improve": len(observed),
            "missing_p_improve": len(values) - len(observed),
            "median_p_improve": statistics.median(observed) if observed else None,
            "max_p_improve": max(observed, default=None),
            "scores": [{"candidate_id": candidate["id"], "objective_delta": candidate["objective_delta"],
                        "p_improve": _score(candidate, "improve"),
                        "p_neutral": _score(candidate, "neutral"),
                        "qualified": candidate["external_evaluation"].get("qualified")}
                       for candidate in candidates]}


def _recorded_stop_reason(result: dict[str, Any] | None,
                          state: dict[str, Any] | None) -> tuple[str | None, str | None]:
    # STOPPED is a lifecycle status, not a reason. Do not infer a reason from budgets.
    if isinstance(result, dict) and isinstance(result.get("stop_reason"), str) and result["stop_reason"]:
        return result["stop_reason"], "run-result.json"
    if isinstance(result, dict) and result.get("status") in {
        "CANDIDATE_TARGET_REACHED", "STEP_LIMIT_REACHED"
    }:
        return result["status"], "run-result.json:status"
    history = state.get("memory", {}).get("decision_history", []) if isinstance(state, dict) else []
    if isinstance(history, list):
        for decision in reversed(history):
            if (isinstance(decision, dict) and decision.get("action") == "STOP"
                    and isinstance(decision.get("reason"), str) and decision["reason"]):
                return decision["reason"], "final-state.json:memory.decision_history"
    search = state.get("search", {}) if isinstance(state, dict) else {}
    if isinstance(search, dict) and isinstance(search.get("stop_reason"), str) and search["stop_reason"]:
        return search["stop_reason"], "final-state.json"
    return None, None


def _analyze_seed(folder: Path, run: str, case: dict[str, Any],
                  expected: str) -> tuple[dict[str, Any], dict[str, Any]]:
    missing: list[str] = []
    invalid: list[str] = []
    paths = {name: folder / name for name in ("final-state.json", "run-result.json", "run-config.json")}
    state = _read_json(paths["final-state.json"], missing, invalid)
    result = _read_json(paths["run-result.json"], missing, invalid)
    config = _read_json(paths["run-config.json"], missing, invalid)
    objective = (state.get("task", {}).get("objective", {}).get("direction")
                 if isinstance(state, dict) else None)
    configured_objective = config.get("objective_direction") if config is not None else None
    seed = config.get("seed") if config is not None else None
    run_status = result.get("status") if result is not None else None
    stop_reason, stop_source = _recorded_stop_reason(result, state)
    row: dict[str, Any] = {
        "run": run, "seed": seed, "source": str(folder),
        "literature_effect_direction": "neutral", "task_objective_direction": objective,
        "configured_objective_direction": configured_objective,
        "run_status": run_status, "stop_reason": stop_reason, "stop_reason_source": stop_source,
        "missing_results": missing, "invalid_results": invalid,
    }
    peg: dict[str, Any] = {"run": run, "seed": seed, "source": str(folder)}
    if state is None or config is None:
        row["status"] = "incomplete_inputs"
        peg.update(status=row["status"], missing_results=missing, invalid_results=invalid)
        return row, peg
    if (config.get("case_id") != "C7" or not isinstance(seed, int)
            or isinstance(seed, bool) or seed != 41 + int(run[-1])):
        row["status"] = "invalid_run_config"
        peg["status"] = row["status"]
        return row, peg
    if configured_objective != "neutral" or objective != "neutral":
        row["status"] = "non_neutral_pool_excluded"
        peg["status"] = row["status"]
        return row, peg
    if state.get("task", {}).get("source_sequence") != case["parent_sequence"]:
        row["status"] = "parent_sequence_mismatch"
        peg["status"] = row["status"]
        return row, peg
    candidates = state.get("candidates", {}).get("candidates")
    if not isinstance(candidates, list) or any(not isinstance(item, dict) for item in candidates):
        row["status"] = "invalid_candidates"
        peg["status"] = row["status"]
        return row, peg
    if result is not None and (result.get("candidate_count") not in (None, len(candidates))
                               or result.get("candidate_target") not in
                               (None, config.get("candidate_target"))):
        row["status"] = "inconsistent_run_result"
        row["candidate_count"] = len(candidates)
        row["reported_candidate_count"] = result.get("candidate_count")
        peg["status"] = row["status"]
        return row, peg

    evaluated = [item for item in candidates if isinstance(item.get("external_evaluation"), dict)]
    rankable = [item for item in evaluated if _number(item.get("objective_delta")) is not None
                and isinstance(item.get("id"), str)]
    ranked = sorted(rankable, key=lambda item: (-float(item["objective_delta"]), item["id"]))
    gated = [item for item in ranked if item["external_evaluation"].get("qualified") is True]
    predicted = [_pair_direction(item) if all(_score(item, d) is not None for d in PROBABILITIES)
                 else None for item in evaluated]
    valid_predictions = sum(value is not None for value in predicted)
    passed = sum(item["external_evaluation"].get("qualified") is True for item in evaluated)
    pegylated = [item for item in candidates if isinstance(item.get("operations"), list)
                 and any(isinstance(op, dict) and op.get("type") == "PEGYLATION"
                         for op in item["operations"])]
    matches = []
    malformed = []
    for candidate in candidates:
        try:
            match = _fingerprint(candidate["operations"], case["parent_sequence"]) == expected
        except (KeyError, TypeError, ValueError) as exc:
            malformed.append({"candidate_id": candidate.get("id"), "error": f"{type(exc).__name__}: {exc}"})
            continue
        if match:
            candidate_id = candidate.get("id")
            evaluation = candidate.get("external_evaluation") or {}
            matches.append({
                "candidate_id": candidate_id,
                "qualified": evaluation.get("qualified"),
                "objective_delta": candidate.get("objective_delta"),
                "p_improve": _score(candidate, "improve"),
                "p_neutral": _score(candidate, "neutral"),
                "p_worsen": _score(candidate, "worsen"),
                "full_rank": next((i for i, item in enumerate(ranked, 1) if item is candidate), None),
                "post_gate_rank": next((i for i, item in enumerate(gated, 1) if item is candidate), None),
            })
    budget = state.get("search", {}).get("budget", {})
    row.update({
        "status": "analyzed" if result is not None and run_status in {
            "STOPPED", "CANDIDATE_TARGET_REACHED", "STEP_LIMIT_REACHED"
        } else "incomplete_result",
        "candidate_count": len(candidates), "target_candidate_count": config.get("candidate_target"),
        "evaluated_count": len(evaluated), "rankable_count": len(ranked),
        "passed_gate_count": passed, "rankable_passed_gate_count": len(gated),
        "predicted_neutral_count": predicted.count("neutral"),
        "predicted_neutral_fraction_of_classifiable": (
            predicted.count("neutral") / valid_predictions if valid_predictions else None),
        "classifiable_count": valid_predictions,
        "missing_pair_probabilities_count": len(evaluated) - valid_predictions,
        "gate_passed_but_predicted_non_neutral_count": sum(
            item["external_evaluation"].get("qualified") is True and direction != "neutral"
            for item, direction in zip(evaluated, predicted)),
        "remaining_iterations": budget.get("remaining_iterations") if isinstance(budget, dict) else None,
        "remaining_tool_calls": budget.get("tool_calls_remaining") if isinstance(budget, dict) else None,
        "p_improve_top20_by_neutral_delta": _probability_summary(ranked[:20]),
        "p_improve_post_gate_top20_by_neutral_delta": _probability_summary(gated[:20]),
        "pegylation_candidate_count": len(pegylated),
        "exact_pegylation_match_count": len(matches),
        "invalid_operation_records": malformed,
    })
    peg.update(status=row["status"], pegylation_candidate_count=len(pegylated),
               exact_match_count=len(matches), exact_matches=matches,
               full_rank=min((match["full_rank"] for match in matches
                              if match["full_rank"] is not None), default=None),
               post_gate_rank=min((match["post_gate_rank"] for match in matches
                                   if match["post_gate_rank"] is not None), default=None),
               invalid_operation_records=malformed)
    return row, peg


def analyze(repro_root: Path, output: Path, *, manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Write only two new summary files under an explicitly chosen output directory."""
    manifest = load_manifest(manifest_path)
    case = next(item for item in manifest["cases"] if item["case_id"] == "C7")
    expected = _fingerprint(case["expected_operations"], case["parent_sequence"])
    rows, peg_rows = [], []
    for run in RUNS:
        row, peg = _analyze_seed(repro_root / run / CASE_FOLDER, run, case, expected)
        rows.append(row)
        peg_rows.append(peg)
    analyzed = [row for row in rows if row["status"] == "analyzed"]
    seeds = [row["seed"] for row in analyzed]
    manifest_direction = case.get("literature_effect_direction")
    status = ("complete" if len(analyzed) == len(RUNS) and len(set(seeds)) == len(RUNS)
              and manifest_direction == "neutral" else "incomplete_or_provenance_mismatch")
    summary: dict[str, Any] = {
        "status": status, "case_id": "C7", "source_root": str(repro_root),
        "manifest": str(manifest_path), "manifest_literature_effect_direction": manifest_direction,
        "literature_effect_direction": "neutral", "expected_task_objective_direction": "neutral",
        "manifest_label_matches_corrected_literature": manifest_direction == "neutral",
        "runs_expected": len(RUNS), "runs_analyzed": len(analyzed),
        "distinct_analyzed_seeds": len(set(seeds)), "per_seed": rows,
        "across_seeds": {key: {
            "n": len(analyzed), "mean": statistics.fmean(row[key] for row in analyzed) if analyzed else None,
            "sample_sd": statistics.stdev(row[key] for row in analyzed) if len(analyzed) > 1 else None,
        } for key in ("candidate_count", "passed_gate_count", "predicted_neutral_count")},
        "limitations": (
            "Literature neutral is the corrected C7 matched-endpoint interpretation; the manifest "
            "label is checked for agreement without changing the manifest. These are distinct-seed "
            "descriptive results, "
            "not a same-seed determinism check or independent MIC replicates. Objective delta and "
            "P(improve)/P(neutral) are frozen-model predictions, not measured MIC changes. "
            "Qualified uses the persisted neutral gate; STOPPED alone does not supply stop_reason. "
            "Historical improve/worsen pools and the offline neutral reranking of the old improve "
            "pool are excluded; neither is a genuine neutral-objective search."
        ),
    }
    peg_summary = {
        "status": status, "case_id": "C7", "literature_effect_direction": "neutral",
        "expected_task_objective_direction": "neutral", "expected_operations": case["expected_operations"],
        "matching_method": "reviewer_experiments._fingerprint semantic operation matching",
        "ranking_method": "neutral task objective_delta descending, candidate ID ascending; post_gate is persisted qualified",
        "per_seed": peg_rows,
        "exact_match_seeds": sum(item.get("exact_match_count", 0) > 0 for item in peg_rows),
        "post_gate_match_seeds": sum(item.get("post_gate_rank") is not None for item in peg_rows),
        "limitations": summary["limitations"],
    }
    destinations = (output / "aggregated_analysis.json", output / "pegylation_analysis.json")
    if any(path.exists() for path in destinations):
        raise FileExistsError("refusing to overwrite existing analysis outputs: " + str(output))
    if output.resolve().is_relative_to(repro_root.resolve()):
        raise ValueError("analysis output must be separate from the run input tree")
    write_json(destinations[0], summary)
    write_json(destinations[1], peg_summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repro-root", required=True, type=Path,
                        help="Root containing run1/run2/run3/single_agent_case7_100")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path,
                        help="Separate analysis directory (default: sibling <repro-root>_analysis)")
    args = parser.parse_args()
    output = args.output or args.repro_root.with_name(args.repro_root.name + "_analysis")
    summary = analyze(args.repro_root, output, manifest_path=args.manifest)
    print(json.dumps({"status": summary["status"], "runs_analyzed": summary["runs_analyzed"],
                      "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
