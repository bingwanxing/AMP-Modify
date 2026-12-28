"""Post-hoc neutral reranking of archived improve-direction C7 candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from single_agent.case_recall import load_manifest
from single_agent.reviewer_experiments import _fingerprint, write_json
from single_agent.tools.jiayifilter import pair_effect_direction


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/single_agent_case7_100/final-state.json"
OUTPUT = ROOT / "outputs/negative_case_c7/neutral_replay/analysis.json"


def analyze(source: Path = SOURCE) -> dict[str, object]:
    raw = json.loads(source.read_text(encoding="utf-8"))
    if raw["task"]["objective"]["direction"] != "improve":
        raise ValueError("neutral replay expects a historical improve-direction search")
    case = next(c for c in load_manifest()["cases"] if c["case_id"] == "C7")
    expected = _fingerprint(case["expected_operations"], case["parent_sequence"])
    rows = []
    for candidate in raw["candidates"]["candidates"]:
        evaluation = candidate.get("external_evaluation")
        if not evaluation:
            continue
        scores = evaluation["secondary_scores"]
        rows.append({
            "id": candidate["id"],
            "predicted_effect": pair_effect_direction(scores),
            "p_improve": scores["pair_improve_probability"],
            "p_neutral": scores["pair_neutral_probability"],
            "p_worsen": scores["pair_worsen_probability"],
            "neutral_gate": candidate["constraint_check"]["passed"]
            and pair_effect_direction(scores) == "neutral",
            "exact_peg_proxy": _fingerprint(candidate["operations"], case["parent_sequence"]) == expected,
        })
    ranked = sorted(rows, key=lambda item: (-item["p_neutral"], item["id"]))
    gated = [item for item in ranked if item["neutral_gate"]]
    peg = next((item for item in ranked if item["exact_peg_proxy"]), None)
    result = {
        "status": "post_hoc_neutral_replay_not_new_search",
        "source": str(source),
        "source_objective": "improve",
        "hypothetical_objective": "neutral",
        "literature_effect_direction": case["literature_effect_direction"],
        "evaluated": len(rows),
        "neutral_gate_count": len(gated),
        "neutral_top20": ranked[:20],
        "exact_peg": None if peg is None else {
            **peg,
            "full_rank": ranked.index(peg) + 1,
            "post_gate_rank": gated.index(peg) + 1 if peg in gated else None,
        },
        "limitations": "Only the old improve-direction candidate pool is reranked. No neutral "
        "Planner, generator, evaluator, or independent MIC measurement has run. The "
        "MPEG6_ACETYL template is an inexact proxy for the published PEG product.",
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = analyze(args.source)
    write_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in {"neutral_top20", "limitations"}}, indent=2))


if __name__ == "__main__":
    main()
