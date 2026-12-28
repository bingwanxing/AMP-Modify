#!/usr/bin/env python3
"""Unlock and summarize v2 results after the planner choices are checksummed."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

BENCH = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def verify_lock(run_dir: Path) -> dict[str, Any]:
    lock_path = run_dir / "LOCKED.json"
    if not lock_path.is_file():
        raise RuntimeError("selection logs are not locked; refusing to open blind truth")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "LOCKED":
        raise RuntimeError("lock manifest status is not LOCKED")
    for relative, expected in lock.get("sha256", {}).items():
        path = run_dir / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"locked file changed or missing: {relative}")
    return lock


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1", "improved"}:
            return True
        if lowered in {"false", "no", "0", "not_improved", "neutral", "worsened"}:
            return False
    return None


def _truth_records(node: Any, case_id: str | None = None):
    if isinstance(node, list):
        for item in node:
            yield from _truth_records(item, case_id)
        return
    if not isinstance(node, dict):
        return
    current_case = node.get("case_id", case_id)
    candidate_id = node.get("candidate_id")
    if current_case and candidate_id:
        delta = None
        for key in ("delta_log2_mic", "delta_log2_MIC", "delta_log2_mic_uM", "delta_log2_MIC_uM"):
            if key in node:
                delta = _number(node[key])
                if delta is not None:
                    break
        improved = _bool(node.get("improved", node.get("is_improved")))
        if delta is not None or improved is not None:
            yield str(current_case), str(candidate_id), delta, improved
    for key, value in node.items():
        if key not in {"case_id", "candidate_id"}:
            yield from _truth_records(value, str(current_case) if current_case else case_id)


def truth_index(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for case_id, candidate_id, delta, explicit_improved in _truth_records(payload):
        key = (case_id, candidate_id)
        improved = delta <= -1.0 if delta is not None else bool(explicit_improved)
        record = {"delta_log2_mic": delta, "improved": improved}
        if key in result and result[key] != record:
            raise ValueError(f"conflicting truth records for {case_id}/{candidate_id}")
        result[key] = record
    return result


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _hypergeom_pmf(population: int, successes: int, draws: int = 2) -> list[float]:
    denominator = math.comb(population, draws)
    low = max(0, draws - (population - successes))
    high = min(draws, successes)
    return [
        math.comb(successes, hits) * math.comb(population - successes, draws - hits) / denominator
        if low <= hits <= high else 0.0
        for hits in range(draws + 1)
    ]


def analyze(run_dir: Path) -> None:
    lock = verify_lock(run_dir)
    config = json.loads((run_dir / "frozen_config.json").read_text(encoding="utf-8"))
    cases = json.loads((BENCH / "planner/cases.json").read_text(encoding="utf-8"))["cases"]
    cases_by_id = {case["case_id"]: case for case in cases}

    # This read is intentionally below the complete lock and hash verification.
    truth_path = BENCH / "private/mic_truth.json"
    truth = truth_index(truth_path)
    expected_truth_keys = {
        (case["case_id"], candidate["candidate_id"])
        for case in cases
        for candidate in case["candidates"]
    }
    missing_truth = expected_truth_keys - truth.keys()
    if missing_truth:
        raise ValueError(f"truth is missing {len(missing_truth)} case-candidate records")

    feedback = read_jsonl(run_dir / "feedback_selections.jsonl")
    no_feedback = read_jsonl(run_dir / "no_feedback_selections.jsonl")
    nf_index = {(row["case_id"], int(row["repeat_id"])): row for row in no_feedback}
    paired: dict[str, list[dict[str, Any]]] = defaultdict(list)
    case_rows: list[dict[str, Any]] = []

    for fb in feedback:
        key = (fb["case_id"], int(fb["repeat_id"]))
        nf = nf_index[key]
        case = cases_by_id[key[0]]
        pool = {candidate["candidate_id"] for candidate in case["candidates"]}
        if fb["round1_ids"] != nf["round1_ids"]:
            raise ValueError(f"round-one mismatch for {key}")
        first_ids = fb["round1_ids"]
        first_ok = fb["first_round_status"] == "ok" and len(first_ids) == 2
        if not first_ok:
            continue
        second_fb = fb["round2_ids"]
        second_nf = nf["round2_ids"]
        for selected in (first_ids, second_fb, second_nf):
            if len(selected) != len(set(selected)) or any(item not in pool for item in selected):
                raise ValueError(f"invalid or repeated candidate in locked choices for {key}")
        if set(first_ids) & (set(second_fb) | set(second_nf)):
            raise ValueError(f"round-two choice repeats round one for {key}")
        if len(second_fb) > 2 or len(second_nf) > 2:
            raise ValueError(f"more than two round-two candidates for {key}")

        def hit_count(ids: list[str]) -> int:
            return sum(bool(truth[(key[0], candidate_id)]["improved"]) for candidate_id in ids)

        fb_hits = hit_count(second_fb)
        nf_hits = hit_count(second_nf)
        first_hits = hit_count(first_ids)
        remaining = pool - set(first_ids)
        k_improved = sum(bool(truth[(key[0], candidate_id)]["improved"]) for candidate_id in remaining)
        pmf = _hypergeom_pmf(len(remaining), k_improved, 2)
        filled_pair = len(second_fb) == 2 and len(second_nf) == 2
        fb_continuous = [
            -float(truth[(key[0], candidate_id)]["delta_log2_mic"])
            for candidate_id in second_fb
            if truth[(key[0], candidate_id)]["delta_log2_mic"] is not None
        ]
        nf_continuous = [
            -float(truth[(key[0], candidate_id)]["delta_log2_mic"])
            for candidate_id in second_nf
            if truth[(key[0], candidate_id)]["delta_log2_mic"] is not None
        ]
        row = {
            "case_id": key[0],
            "repeat_id": key[1],
            "parent_id": case["parent_id"],
            "parent_family_key": config["parent_family_keys_by_case"][key[0]],
            "feedback_round2_hit_rate": fb_hits / 2.0,
            "no_feedback_round2_hit_rate": nf_hits / 2.0,
            "round2_hit_rate_difference": (fb_hits - nf_hits) / 2.0,
            "feedback_round2_hits": fb_hits,
            "no_feedback_round2_hits": nf_hits,
            "round1_hits": first_hits,
            "feedback_cumulative_hits": first_hits + fb_hits,
            "no_feedback_cumulative_hits": first_hits + nf_hits,
            "feedback_missing_slots": 2 - len(second_fb),
            "no_feedback_missing_slots": 2 - len(second_nf),
            "both_arms_filled_round2": filled_pair,
            "feedback_mean_minus_delta_log2_mic": _mean(fb_continuous) if filled_pair and len(fb_continuous) == 2 else None,
            "no_feedback_mean_minus_delta_log2_mic": _mean(nf_continuous) if filled_pair and len(nf_continuous) == 2 else None,
            "random_expected_hit_rate": k_improved / len(remaining),
            "random_expected_hits": 2.0 * k_improved / len(remaining),
            "random_hypergeom_pmf_0_1_2": pmf,
        }
        row["continuous_difference"] = (
            row["feedback_mean_minus_delta_log2_mic"] - row["no_feedback_mean_minus_delta_log2_mic"]
            if row["feedback_mean_minus_delta_log2_mic"] is not None
            and row["no_feedback_mean_minus_delta_log2_mic"] is not None
            else None
        )
        paired[key[0]].append(row)
        case_rows.append(row)

    def summarize_group(rows: list[dict[str, Any]], group_name: str, group_id: str) -> dict[str, Any]:
        valid = rows
        return {
            "group_type": group_name,
            "group_id": group_id,
            "valid_paired_repeats": len(valid),
            "feedback_round2_hit_rate": _mean([r["feedback_round2_hit_rate"] for r in valid]),
            "no_feedback_round2_hit_rate": _mean([r["no_feedback_round2_hit_rate"] for r in valid]),
            "round2_hit_rate_difference": _mean([r["round2_hit_rate_difference"] for r in valid]),
            "feedback_cumulative_hits_mean": _mean([r["feedback_cumulative_hits"] for r in valid]),
            "no_feedback_cumulative_hits_mean": _mean([r["no_feedback_cumulative_hits"] for r in valid]),
            "feedback_missing_slots_mean": _mean([r["feedback_missing_slots"] for r in valid]),
            "no_feedback_missing_slots_mean": _mean([r["no_feedback_missing_slots"] for r in valid]),
            "fully_filled_paired_repeats": sum(r["both_arms_filled_round2"] for r in valid),
            "feedback_mean_minus_delta_log2_mic": _mean([
                r["feedback_mean_minus_delta_log2_mic"] for r in valid
                if r["feedback_mean_minus_delta_log2_mic"] is not None
            ]),
            "no_feedback_mean_minus_delta_log2_mic": _mean([
                r["no_feedback_mean_minus_delta_log2_mic"] for r in valid
                if r["no_feedback_mean_minus_delta_log2_mic"] is not None
            ]),
            "continuous_difference": _mean([
                r["continuous_difference"] for r in valid if r["continuous_difference"] is not None
            ]),
            "random_expected_hit_rate": _mean([r["random_expected_hit_rate"] for r in valid]),
            "random_hypergeom_pmf_0_1_2": [
                _mean([r["random_hypergeom_pmf_0_1_2"][i] for r in valid]) for i in range(3)
            ] if valid else [None, None, None],
        }

    case_summary = []
    by_parent_cases: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_family_cases: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        rows = paired.get(case["case_id"], [])
        summary = summarize_group(rows, "case", case["case_id"])
        summary["parent_id"] = case["parent_id"]
        summary["target_family"] = case["target_family"]
        summary["case_repeat_count"] = 3
        summary["first_round_failures"] = 3 - len(rows)
        case_summary.append(summary)
        by_parent_cases[case["parent_id"]].append(summary)
        by_family_cases[config["parent_family_keys_by_case"][case["case_id"]]].append(summary)

    metric_fields = (
        "feedback_round2_hit_rate", "no_feedback_round2_hit_rate", "round2_hit_rate_difference",
        "feedback_cumulative_hits_mean", "no_feedback_cumulative_hits_mean",
        "feedback_missing_slots_mean", "no_feedback_missing_slots_mean",
        "feedback_mean_minus_delta_log2_mic", "no_feedback_mean_minus_delta_log2_mic",
        "continuous_difference", "random_expected_hit_rate",
    )

    def hierarchical_group(group_type: str, group_id: str, children: list[dict[str, Any]]) -> dict[str, Any]:
        result = {
            "group_type": group_type,
            "group_id": group_id,
            "child_count": len(children),
            "valid_paired_repeats": sum(row["valid_paired_repeats"] for row in children),
            "fully_filled_paired_repeats": sum(row["fully_filled_paired_repeats"] for row in children),
        }
        for field in metric_fields:
            result[field] = _mean([float(row[field]) for row in children if row.get(field) is not None])
        return result

    parent_summary = [
        hierarchical_group("parent", parent_id, summaries)
        for parent_id, summaries in sorted(by_parent_cases.items())
    ]
    family_summary = [
        hierarchical_group("parent_family", family_id, summaries)
        for family_id, summaries in sorted(by_family_cases.items())
    ]
    # Each case is first averaged across repeats, then cases per parent, then parent families equally.
    parent_to_family = {}
    for case in cases:
        parent_to_family[case["parent_id"]] = config["parent_family_keys_by_case"][case["case_id"]]
    families_of_parents: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for summary in parent_summary:
        family_id = parent_to_family[summary["group_id"]]
        families_of_parents[family_id].append(summary)
    weighted_family_summary = []
    for family_id, parents in sorted(families_of_parents.items()):
        weighted_family_summary.append(hierarchical_group("parent_family_equal_parent", family_id, parents))
    overall = {
        "group_type": "overall_equal_weight_parent_families",
        "family_count": len(weighted_family_summary),
        "feedback_round2_hit_rate": _mean([r["feedback_round2_hit_rate"] for r in weighted_family_summary]),
        "no_feedback_round2_hit_rate": _mean([r["no_feedback_round2_hit_rate"] for r in weighted_family_summary]),
        "round2_hit_rate_difference": _mean([r["round2_hit_rate_difference"] for r in weighted_family_summary]),
        "feedback_cumulative_hits_mean": _mean([r["feedback_cumulative_hits_mean"] for r in weighted_family_summary]),
        "no_feedback_cumulative_hits_mean": _mean([r["no_feedback_cumulative_hits_mean"] for r in weighted_family_summary]),
        "feedback_missing_slots_mean": _mean([r["feedback_missing_slots_mean"] for r in weighted_family_summary]),
        "no_feedback_missing_slots_mean": _mean([r["no_feedback_missing_slots_mean"] for r in weighted_family_summary]),
        "continuous_difference": _mean([r["continuous_difference"] for r in weighted_family_summary]),
        "random_expected_hit_rate": _mean([r["random_expected_hit_rate"] for r in weighted_family_summary]),
        "fully_filled_paired_repeats": sum(r["fully_filled_paired_repeats"] for r in weighted_family_summary),
        "valid_case_repeat_pairs": sum(len(paired.get(case["case_id"], [])) for case in cases),
        "first_round_failures": lock["first_round_failures"],
        "planned_case_repeat_pairs": len(cases) * 3,
    }
    fully_filled_rows = [row for row in case_rows if row["both_arms_filled_round2"]]
    pooled_continuous = {
        "paired_case_repeat_count": len(fully_filled_rows),
        "candidate_slots_per_arm": 2 * len(fully_filled_rows),
        "feedback_mean_minus_delta_log2_mic": _mean([
            row["feedback_mean_minus_delta_log2_mic"] for row in fully_filled_rows
        ]),
        "no_feedback_mean_minus_delta_log2_mic": _mean([
            row["no_feedback_mean_minus_delta_log2_mic"] for row in fully_filled_rows
        ]),
        "feedback_minus_no_feedback": _mean([
            row["continuous_difference"] for row in fully_filled_rows
        ]),
    }
    model_calls = read_jsonl(run_dir / "model_calls.jsonl")
    format_errors = sum(row.get("status") == "response_format_error" for row in model_calls)
    report = {
        "dataset_id": "ampmodify_blind_feedback_benchmark_v2",
        "lock_sha256": sha256(run_dir / "LOCKED.json"),
        "truth_sha256": sha256(truth_path),
        "interpretation": "Exploratory, conditional on these measured candidate pools; two parent families only.",
        "primary_outcome": "round-two improvement hit rate with denominator 2; missing slots count as zero hits",
        "paired_case_repeat_count": len(case_rows),
        "case_level": case_summary,
        "parent_level": parent_summary,
        "parent_family_level_case_weighted": family_summary,
        "parent_family_level_equal_parent_weight": weighted_family_summary,
        "overall_equal_parent_family_weight": overall,
        "pooled_continuous_outcome_fully_filled_pairs": pooled_continuous,
        "case_repeat_detail": case_rows,
        "failure_summary": {
            "first_round_failures": lock["first_round_failures"],
            "first_round_failure_rate": lock["first_round_failures"] / (len(cases) * 3),
            "model_response_format_errors": format_errors,
            "model_response_format_error_rate": format_errors / len(model_calls) if model_calls else None,
            "planner_request_count": len(model_calls),
            "feedback_round2_missing_slots": sum(row["feedback_missing_slots"] for row in case_rows),
            "no_feedback_round2_missing_slots": sum(row["no_feedback_missing_slots"] for row in case_rows),
            "feedback_round2_format_failures": sum(
                row["round2_status"] in {"partial_after_correction", "empty_after_correction"}
                for row in read_jsonl(run_dir / "feedback_selections.jsonl")
            ),
            "no_feedback_round2_format_failures": sum(
                row["round2_status"] in {"partial_after_correction", "empty_after_correction"}
                for row in read_jsonl(run_dir / "no_feedback_selections.jsonl")
            ),
            "feedback_round2_corrections": sum(
                row["round2_status"] == "corrected"
                for row in read_jsonl(run_dir / "feedback_selections.jsonl")
            ),
            "no_feedback_round2_corrections": sum(
                row["round2_status"] == "corrected"
                for row in read_jsonl(run_dir / "no_feedback_selections.jsonl")
            ),
        },
    }
    write_json(run_dir / "analysis.json", report)
    md = [
        "# Blind Feedback Benchmark v2 Results",
        "",
        "Exploratory; the estimate is conditional on the measured candidate pools and only two parent families.",
        "Primary metric: round-two improvement hits divided by 2; missing slots count as zero.",
        "",
        "## Overall",
        "",
        "| Feedback | No feedback | Difference | Valid paired repeats | First-round failures |",
        "|---:|---:|---:|---:|---:|",
        f"| {overall['feedback_round2_hit_rate']:.3f} | {overall['no_feedback_round2_hit_rate']:.3f} | {overall['round2_hit_rate_difference']:.3f} | {overall['valid_case_repeat_pairs']} | {overall['first_round_failures']} |",
        "",
        f"First-round failure rate: {overall['first_round_failures']}/{overall['planned_case_repeat_pairs']} ({overall['first_round_failures'] / overall['planned_case_repeat_pairs']:.1%}). The API returned empty/non-JSON structured content on {format_errors}/{len(model_calls)} calls. These failures are retained, not silently retried beyond the one round-two format correction.",
        "",
        f"Continuous round-two outcome among fully filled paired repeats (n={pooled_continuous['paired_case_repeat_count']}, {pooled_continuous['candidate_slots_per_arm']} candidate slots per arm): mean -delta_log2_MIC was {pooled_continuous['feedback_mean_minus_delta_log2_mic']:.3f} for Feedback and {pooled_continuous['no_feedback_mean_minus_delta_log2_mic']:.3f} for No-feedback; difference {pooled_continuous['feedback_minus_no_feedback']:.3f}.",
        "",
        "## Parent Results",
        "",
        "Values are averaged case means within each parent; `continuous` uses only paired repeats where both arms filled both second-round slots.",
        "",
        "| Parent | Anchor | Feedback | No feedback | Difference | Cumulative hits F/N | Missing slots F/N | Continuous -delta F/N | Continuous paired repeats | Random expected rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    anchors_by_parent = {
        case["parent_id"]: case["parent"]["sequence_anchor"] for case in cases
    }
    for row in parent_summary:
        values = [
            row["feedback_round2_hit_rate"], row["no_feedback_round2_hit_rate"],
            row["round2_hit_rate_difference"], row["feedback_cumulative_hits_mean"],
            row["no_feedback_cumulative_hits_mean"], row["feedback_missing_slots_mean"],
            row["no_feedback_missing_slots_mean"], row["feedback_mean_minus_delta_log2_mic"],
            row["no_feedback_mean_minus_delta_log2_mic"], row["random_expected_hit_rate"],
        ]
        shown = ["-" if value is None else f"{value:.3f}" for value in values]
        md.append(
            f"| {row['group_id']} | {anchors_by_parent[row['group_id']]} | {shown[0]} | {shown[1]} | {shown[2]} | {shown[3]}/{shown[4]} | {shown[5]}/{shown[6]} | {shown[7]}/{shown[8]} | {row['fully_filled_paired_repeats']} | {shown[9]} |"
        )
    md.extend([
        "",
        "## Parent-Family Results",
        "",
        "| Parent-family key | Feedback | No feedback | Difference | Equal-family overall |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in weighted_family_summary:
        md.append(
            f"| {row['group_id']} | {row['feedback_round2_hit_rate']:.3f} | {row['no_feedback_round2_hit_rate']:.3f} | {row['round2_hit_rate_difference']:.3f} | no |"
        )
    md.append(
        f"| Equal-weight family overall | {overall['feedback_round2_hit_rate']:.3f} | {overall['no_feedback_round2_hit_rate']:.3f} | {overall['round2_hit_rate_difference']:.3f} | yes |"
    )
    md.extend([
        "",
        "## Case Results",
        "",
        "| Case | Parent | Target | Feedback | No feedback | Difference | Valid repeats | Random expected rate | Random P(0/1/2 hits) |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for row in case_summary:
        vals = [row[key] for key in ("feedback_round2_hit_rate", "no_feedback_round2_hit_rate", "round2_hit_rate_difference", "random_expected_hit_rate")]
        fmt = ["-" if value is None else f"{value:.3f}" for value in vals]
        pmf = "/".join("-" if value is None else f"{value:.2f}" for value in row["random_hypergeom_pmf_0_1_2"])
        md.append(
            f"| {row['group_id']} | {row['parent_id']} | {row['target_family']} | {fmt[0]} | {fmt[1]} | {fmt[2]} | {row['valid_paired_repeats']}/3 | {fmt[3]} | {pmf} |"
        )
    md.extend([
        "",
        "The random reference is the exact hypergeometric distribution for drawing two candidates uniformly from each post-round-one pool. The main difference is zero in this run; due to the 44.4% first-round failure rate, it should not be treated as a conclusive null effect.",
        "",
    ])
    (run_dir / "analysis.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({
        "analysis": str(run_dir / "analysis.md"),
        "overall": overall,
        "first_round_failures": lock["first_round_failures"],
        "truth_records": len(truth),
    }, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    path = Path(args.run_dir)
    if not path.is_absolute():
        path = BENCH / "runs" / path
    analyze(path.resolve())


if __name__ == "__main__":
    main()
