"""Audit 24 archived improve runs plus three separately run C7 neutral searches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from single_agent.reviewer_experiments import write_json


ROOT = Path(__file__).resolve().parents[1] / "outputs"


def merge(old_summary: Path, old_runs: Path, c7_summary: Path) -> dict:
    old = json.loads(old_summary.read_text(encoding="utf-8"))
    runs = json.loads(old_runs.read_text(encoding="utf-8"))
    c7 = json.loads(c7_summary.read_text(encoding="utf-8"))
    if (old["runs_available"] != 24 or old["required_runs"] != 24
            or old["excluded_cases"] != ["C7"] or len(runs) != 24
            or c7["status"] != "complete" or c7["runs_analyzed"] != 3):
        raise ValueError("incomplete 24+3 input protocols; refusing merged report")
    if ({(r["case_id"], r["seed"]) for r in runs}
            != {(f"C{i}", seed) for i in (2, 3, 4, 5, 6, 8, 9, 10)
                for seed in (42, 43, 44)}
            or any(r["status"] != "analyzed" or r["objective_direction"] != "improve"
                   for r in runs)):
        raise ValueError("archived improve-run coverage/direction does not match 8x3")
    if ({r["seed"] for r in c7["per_seed"]} != {42, 43, 44}
            or any(r["status"] != "analyzed" or r["task_objective_direction"] != "neutral"
                   for r in c7["per_seed"])):
        raise ValueError("new C7 runs must be three distinct completed neutral searches")
    return {
        "status": "complete_with_underfilled_pools",
        "runs_available": 27,
        "required_runs": 27,
        "source_protocols": [
            {"cases": "C2-C6,C8-C10", "objective": "improve", "count": 24,
             "summary": str(old_summary), "runs": str(old_runs)},
            {"cases": "C7", "objective": "neutral", "count": 3,
             "summary": str(c7_summary)},
        ],
        "per_case_candidate_count_variance": [
            {"case_id": row["case_id"], "runs_available": row["runs_available"],
             "mean": row["candidate_count_mean"], "sample_sd": row["candidate_count_sample_sd"]}
            for row in old["variance"]
        ] + [{"case_id": "C7", "runs_available": 3,
              "mean": c7["across_seeds"]["candidate_count"]["mean"],
              "sample_sd": c7["across_seeds"]["candidate_count"]["sample_sd"]}],
        "c7_neutral_gate_per_100_slots": {
            "mean": c7["across_seeds"]["passed_gate_count"]["mean"] / 100,
            "sample_sd": c7["across_seeds"]["passed_gate_count"]["sample_sd"] / 100,
            "per_seed": {str(r["seed"]): r["passed_gate_count"] / 100
                         for r in c7["per_seed"]},
        },
        "limitations": "24 archived improve runs and 3 independent neutral-objective C7 runs "
        "are combined for coverage only, not pooled as one optimization target. Distinct seeds "
        "measure seed sensitivity, not same-seed determinism. The 100-slot allocator can stop "
        "before 100 valid candidates or the 50-iteration/150-call ceilings. Gates are frozen "
        "model predictions, not measured MIC. C7 uses a structurally inexact PEG proxy.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = merge(
        ROOT / "reviewer_experiments/reproducibility/summary_statistics.json",
        ROOT / "reviewer_experiments/reproducibility/all_runs_raw.json",
        ROOT / "negative_case_c7/neutral_50x150_seed42_44_final_analysis/aggregated_analysis.json",
    )
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing report: {args.output}")
    write_json(args.output, result)
    print(json.dumps({"status": result["status"], "runs_available": result["runs_available"],
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
