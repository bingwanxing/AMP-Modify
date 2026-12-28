"""Reproducible audits for the literature recall reviewer experiments.

Offline audits are separate from model inference: missing search states are reported,
never replaced with fabricated predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from generation.combiner import normalize_operations, operation_semantic_fingerprint
from generation.modification_events import modification_event_from_operation
from generation.validator import GenerationRuleValidator
from single_agent.case_recall import load_manifest
from smiles.compiler import CandidateStructureCompiler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "reviewer_experiments"
KS = (5, 10, 20, 50)
HISTORICAL_RANKING_STATES = {
    "C2": "dynamic_budget_c2_100_20260829/cases/C2/agent/state.json",
    "C3": "dynamic_budget_remaining_5_100_20260830/cases/C3/agent/state.json",
    "C4": "dynamic_budget_c4_100_stratified_type_cap_fallback_20260828/cases/C4/agent/state.json",
    "C5": "dynamic_budget_remaining_5_100_20260830/cases/C5/agent/state.json",
    "C6": "dynamic_budget_remaining_5_100_20260830/cases/C6/agent/state.json",
    "C7": "single_agent_case7_100/final-state.json",
    "C8": "dynamic_budget_remaining_5_100_20260830/cases/C8/agent/state.json",
    "C9": "single_agent_case9_100/final-state.json",
    "C10": "dynamic_budget_remaining_5_100_20260830/cases/C10/agent/state.json",
}


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def audit_panel(panel_path: Path, output: Path) -> dict[str, Any]:
    pack = json.loads(panel_path.read_text(encoding="utf-8"))
    rows = []
    for case in pack["cases"]:
        scoring = case["scoring_input"]
        fields = {
            "parent_sequence": bool(scoring["parent"].get("seq")),
            "modified_sequence": bool(scoring["modified"].get("seq")),
            "modification_events": bool(scoring["modified"].get("events")),
            "structured_mic_extraction": bool(case.get("paper_extraction")),
            "doi": bool(case.get("doi")),
        }
        rows.append({
            "case_id": case["case_id"],
            "doi": case.get("doi"),
            "target_family": case.get("primary_organism_head"),
            "literature_label": case.get("literature_label"),
            "reported_prediction": case["ours"]["counted_prediction"],
            "structure_fidelity": case.get("structure_fidelity"),
            "field_presence": fields,
            "reported_overlap_claim": case.get("overlap", {}).get("claim"),
        })
    summary = {
        "source": str(panel_path),
        "status": "precomputed_literature_panel_not_closed_loop",
        "endpoints": len(rows),
        "distinct_papers": len({row["doi"] for row in rows}),
        "reported_correct": sum(row["literature_label"] == row["reported_prediction"] for row in rows),
        "fidelity_counts": {label: sum(row["structure_fidelity"] == label for row in rows)
                            for label in sorted({row["structure_fidelity"] for row in rows})},
        "training_overlap_independently_verified": False,
        "reason": "The archive contains precomputed predictions and a textual overlap claim, not "
                  "model checkpoints, a training index, runtime retrieval logs, or blinded feedback runs.",
        "cases": rows,
    }
    write_json(output / "independent_validation" / "extra_cases_summary.json", summary)
    return summary


def audit_structures(output: Path) -> dict[str, Any]:
    from rdkit import Chem
    from rdkit.Chem import Draw, rdMolDescriptors

    compiler = CandidateStructureCompiler()
    manifest = load_manifest()
    results = []
    image_dir = output / "structure_verification" / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for case in manifest["cases"]:
        inherited = case["inherited_operations"]
        try:
            if inherited:
                parent = compiler.compile_operations(case["parent_sequence"], inherited,
                                                     max_operations=len(inherited))
                context = {"isomeric_smiles": parent.isomeric_smiles,
                           "reconstruction_operations": inherited,
                           "modification_events": [modification_event_from_operation(op)
                                                   for op in inherited]}
                modified = compiler.compile_with_parent_context(
                    case["parent_sequence"], case["expected_operations"], context)
            else:
                parent = compiler.compile_parent(case["parent_sequence"])
                modified = compiler.compile_operations(case["parent_sequence"],
                                                       case["expected_operations"],
                                                       max_operations=len(case["expected_operations"]))
            molecule = Chem.MolFromSmiles(modified.isomeric_smiles)
            if molecule is None:
                raise ValueError("RDKit rejected compiled SMILES")
            result = {
                "case_id": case["case_id"], "status": "compiled_not_literature_verified",
                "parent_smiles": parent.isomeric_smiles,
                "modified_smiles": modified.isomeric_smiles,
                "modified_formula": rdMolDescriptors.CalcMolFormula(molecule),
                "modified_ring_count": rdMolDescriptors.CalcNumRings(molecule),
                "structure_key": modified.structure_key,
                "operations": case["expected_operations"],
                "image": str(image_dir / f"{case['case_id']}.png"),
            }
            Draw.MolToFile(molecule, result["image"], size=(1600, 900))
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            result = {"case_id": case["case_id"], "status": "compilation_failed",
                      "error": f"{type(exc).__name__}: {exc}"}
        results.append(result)
    summary = {"rdkit_version": Chem.rdBase.rdkitVersion, "cases": results,
               "c8_note": "Compiler uses terminal Glu side-chain carbonyl to N-terminus, "
                          "not head-to-tail closure. Exact match to reported molecule remains unverified."}
    write_json(output / "structure_verification" / "current_structures.json", summary)
    return summary


def _fingerprint(operations: list[dict[str, Any]], sequence: str) -> str:
    return operation_semantic_fingerprint(normalize_operations(
        GenerationRuleValidator(), sequence, operations, min_operations=1,
        max_operations=len(operations)))


def _zscore(values: list[float]) -> list[float]:
    mean = statistics.fmean(values)
    sd = statistics.pstdev(values)
    return [(value - mean) / sd if sd else 0.0 for value in values]


def _pair_direction(candidate: dict[str, Any]) -> str | None:
    scores = candidate["external_evaluation"]["secondary_scores"]
    labels = ("improve", "neutral", "worsen")
    values = [scores.get(f"pair_{label}_probability") for label in labels]
    if any(value is None for value in values):
        return None
    return labels[max(range(len(labels)), key=lambda i: float(values[i]))]


def compare_ranking(state_root: Path, output: Path,
                    state_paths: dict[str, Path] | None = None) -> dict[str, Any]:
    rows = []
    for case in load_manifest()["cases"]:
        case_id = case["case_id"]
        path = (state_paths[case_id] if state_paths is not None else
                state_root / f"single_agent_case{case_id[1:]}_100" / "final-state.json")
        if not path.is_file():
            rows.append({"case_id": case_id, "status": "missing_search_state", "path": str(path)})
            continue
        state = json.loads(path.read_text(encoding="utf-8"))
        candidates = state["candidates"]["candidates"]
        expected = _fingerprint(case["expected_operations"], case["parent_sequence"])
        evaluated = []
        for candidate in candidates:
            evaluation = candidate.get("external_evaluation")
            scores = evaluation.get("secondary_scores", {}) if evaluation else {}
            p = scores.get("pair_improve_probability")
            delta = candidate.get("objective_delta")
            if p is None or delta is None:
                continue
            evaluated.append({"id": candidate["id"], "p": float(p), "delta": float(delta),
                              "qualified": bool(evaluation["qualified"]),
                              "expected": _fingerprint(candidate["operations"], case["parent_sequence"]) == expected})
        p_norm = _zscore([item["p"] for item in evaluated]) if evaluated else []
        d_norm = _zscore([item["delta"] for item in evaluated]) if evaluated else []
        for index, item in enumerate(evaluated):
            for alpha in (0.3, 0.5, 0.7):
                item[f"combined_{alpha}"] = alpha * p_norm[index] + (1 - alpha) * d_norm[index]
        strategies = ("delta", "p", "combined_0.3", "combined_0.5", "combined_0.7")
        ranks = {}
        for strategy in strategies:
            full = sorted(evaluated, key=lambda item: (-item[strategy], item["id"]))
            qualified = [item for item in full if item["qualified"]]
            ranks[strategy] = {
                "full": next((i for i, item in enumerate(full, 1) if item["expected"]), None),
                "post_gate": next((i for i, item in enumerate(qualified, 1) if item["expected"]), None),
            }
        rows.append({"case_id": case_id, "status": "analyzed", "path": str(path),
                     "objective_direction": state.get("task", {}).get("objective", {}).get("direction", "improve"),
                     "total": len(candidates), "evaluated": len(evaluated),
                     "qualified": sum(item["qualified"] for item in evaluated), "ranks": ranks,
                     "score_note": "delta is ΔP(active) from the binary head, not ordinal ΔMIC"})
    available = [row for row in rows if row["status"] == "analyzed"]
    recalls = {strategy: {f"post_gate_recall_at_{k}": {
        "hits": sum(row["ranks"][strategy]["post_gate"] is not None
                    and row["ranks"][strategy]["post_gate"] <= k for row in available),
        "denominator": len(available)} for k in KS}
        for strategy in ("delta", "p", "combined_0.3", "combined_0.5", "combined_0.7")}
    summary = {"status": "complete" if len(available) == 9 else "incomplete_inputs",
               "available_cases": len(available), "missing_cases": 9 - len(available),
               "gating": "pair improve argmax (external_evaluation.qualified)",
               "combined_normalization": "per-case z-score over evaluated candidates",
               "historical_c7_direction": "improve (legacy pool); fresh neutral C7 runs use a separate protocol",
               "per_case": rows, "recall": recalls}
    write_json(output / "ranking_comparison" / "per_case_ranks.json", summary)
    write_json(output / "ranking_comparison" / "recall_at_k.json", recalls)
    csv_path = output / "ranking_comparison" / "qualified_vs_full_ranks.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("case_id", "status", "strategy", "full_rank", "post_gate_rank"))
        for row in rows:
            for strategy, rank in row.get("ranks", {}).items():
                writer.writerow((row["case_id"], row["status"], strategy, rank["full"], rank["post_gate"]))
    plot_ranking(summary, output)
    return summary


def plot_ranking(summary: dict[str, Any], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    strategies = list(summary["recall"])
    cases = [row for row in summary["per_case"] if row["status"] == "analyzed"]
    if not cases:
        return
    full_hits = [sum(row["ranks"][strategy]["full"] is not None
                     and row["ranks"][strategy]["full"] <= 20 for row in cases)
                 for strategy in strategies]
    gated_hits = [summary["recall"][strategy]["post_gate_recall_at_20"]["hits"]
                  for strategy in strategies]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    xs = list(range(len(strategies)))
    ax.bar([x - 0.2 for x in xs], full_hits, 0.4, label="Full", color="#287e75")
    ax.bar([x + 0.2 for x in xs], gated_hits, 0.4, label="Post-gate", color="#d28b37")
    ax.set_xticks(xs, [x.replace("combined_", "blend ") for x in strategies])
    ax.set_ylabel(f"Literature edits in Top-20 (of {len(cases)} cases)")
    ax.set_ylim(0, len(cases))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "ranking_comparison" / "strategy_comparison_plot.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    values = [[row["ranks"][strategy]["full"] or 101 for strategy in strategies] for row in cases]
    image = ax.imshow(values, cmap="YlGnBu", vmin=1, vmax=101, aspect="auto")
    ax.set_yticks(range(len(cases)), [row["case_id"] for row in cases])
    ax.set_xticks(xs, [x.replace("combined_", "blend ") for x in strategies], rotation=30)
    for y, row in enumerate(cases):
        for x, strategy in enumerate(strategies):
            value = row["ranks"][strategy]["full"]
            ax.text(x, y, str(value) if value is not None else "-", ha="center", va="center",
                    color="white" if (value or 101) > 55 else "black", fontsize=8)
    fig.colorbar(image, ax=ax, label="Full rank (101 = not found)")
    fig.tight_layout()
    fig.savefig(output / "ranking_comparison" / "rank_changes_heatmap.png", dpi=180)
    plt.close(fig)


def audit_c7(output: Path) -> dict[str, Any]:
    parent_um = 16 / 1535.8 * 1000
    modified_um = 32 / 1872.3 * 1000
    ratio = modified_um / parent_um
    result = {
        "case_id": "C7", "reported_parent_mic_ug_ml": 16,
        "reported_modified_mic_ug_ml": 32,
        "reported_parent_mw_g_mol": 1535.8,
        "reported_modified_mw_g_mol": 1872.3,
        "primary_source_doi": "10.3390/pharmaceutics15051391",
        "primary_paper_mic_table": 2,
        "primary_paper_mass_table": 1,
        "matched_strain": "Staphylococcus aureus MRSA0017",
        "calculated_parent_mic_um": parent_um,
        "calculated_modified_mic_um": modified_um,
        "calculated_modified_over_parent": ratio,
        "label_if_same_matched_endpoint": "worsen" if ratio >= 2 else "neutral",
        "current_manifest_label": next(case["literature_effect_direction"]
                                       for case in load_manifest()["cases"]
                                       if case["case_id"] == "C7"),
        "primary_paper_matched_endpoint_verified": True,
        "original_mic_records_available": True,
        "raw_replicate_level_mic_records_available": False,
        "status": ("matched_primary_paper_staph_endpoint_neutral_manifest_"
                   + next(case["literature_effect_direction"] for case in load_manifest()["cases"]
                          if case["case_id"] == "C7")),
    }
    write_json(output / "negative_case_c7" / "label_check.json", result)
    return result


def audit_c7_worsen_replay(state_root: Path, output: Path) -> dict[str, Any]:
    """Reinterpret stored scores only; the legacy improve search is not rerun."""
    case = next(item for item in load_manifest()["cases"] if item["case_id"] == "C7")
    path = state_root / "single_agent_case7_100" / "final-state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    if state["task"]["objective"]["direction"] != "improve":
        raise ValueError("C7 legacy replay requires an improve-direction source pool")
    candidates = [c for c in state["candidates"]["candidates"]
                  if c.get("external_evaluation") and c.get("objective_delta") is not None]
    ranked = sorted(candidates, key=lambda c: (float(c["objective_delta"]), c["id"]))
    gated = [c for c in ranked if _pair_direction(c) == "worsen"]
    expected = _fingerprint(case["expected_operations"], case["parent_sequence"])
    exact = next((c for c in ranked if _fingerprint(c["operations"], case["parent_sequence"])
                  == expected), None)
    result = {"status": "post_hoc_not_a_worsen_direction_search",
              "source": str(path), "source_objective_direction": "improve",
              "hypothetical_objective_direction": "worsen", "evaluated": len(candidates),
              "worsen_argmax_count": len(gated),
              "exact_peg_full_rank": next((i for i, c in enumerate(ranked, 1)
                                           if exact is not None and c["id"] == exact["id"]), None),
              "exact_peg_post_gate_rank": next((i for i, c in enumerate(gated, 1)
                                                if exact is not None and c["id"] == exact["id"]), None),
              "limitations": "Negating the old improve-direction objective delta and changing the "
                             "pair-argmax gate does not rerun the Planner, generator or frozen evaluator. "
                             "A true worsen-direction search needs a fresh C7 run."}
    write_json(output / "negative_case_c7" / "worsen_direction_replay.json", result)
    return result


def analyze_confidence(state_root: Path, output: Path) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows: list[dict[str, Any]] = []
    c7_analysis: dict[str, Any] = {"status": "missing_search_state"}
    for case in load_manifest()["cases"]:
        path = state_root / f"single_agent_case{case['case_id'][1:]}_100" / "final-state.json"
        if not path.is_file():
            rows.append({"case_id": case["case_id"], "status": "missing_search_state"})
            continue
        candidates = json.loads(path.read_text(encoding="utf-8"))["candidates"]["candidates"]
        evaluated = [candidate for candidate in candidates
                     if candidate.get("external_evaluation") is not None
                     and candidate.get("objective_delta") is not None]
        ranked = sorted(evaluated, key=lambda item: (-float(item["objective_delta"]), item["id"]))
        gated = [item for item in ranked if item["external_evaluation"]["qualified"]]
        top20 = [float(item["external_evaluation"]["secondary_scores"]["pair_improve_probability"])
                 for item in ranked[:20]]
        gated_top20 = [float(item["external_evaluation"]["secondary_scores"]["pair_improve_probability"])
                       for item in gated[:20]]
        row = {"case_id": case["case_id"], "status": "analyzed", "total": len(candidates),
               "evaluated": len(evaluated), "passed_gate": len(gated),
               "gate_fraction": len(gated) / len(evaluated) if evaluated else None,
               "top20_median_p_improve": statistics.median(top20) if top20 else None,
               "top20_max_p_improve": max(top20, default=None),
               "post_gate_top20_median_p_improve": statistics.median(gated_top20) if gated_top20 else None,
               "post_gate_top1_p_improve": gated_top20[0] if gated_top20 else None,
               "post_gate_top1_below_0_7": gated_top20[0] < 0.7 if gated_top20 else None}
        rows.append(row)
        if case["case_id"] != "C7":
            continue
        expected = _fingerprint(case["expected_operations"], case["parent_sequence"])
        peg = [item for item in ranked if any(op.get("type") == "PEGYLATION"
                                             for op in item["operations"])]
        exact = next((item for item in ranked if _fingerprint(item["operations"], case["parent_sequence"])
                      == expected), None)
        c7_analysis = {"status": "analyzed", "case_id": "C7", "total": len(candidates),
                       "evaluated": len(evaluated), "passed_gate": len(gated),
                       "top20_p_improve": top20, "post_gate_top20_p_improve": gated_top20,
                       "pegylation_candidate_count": len(peg),
                       "exact_pegylation": None if exact is None else {
                           "candidate_id": exact["id"],
                           "p_improve": exact["external_evaluation"]["secondary_scores"]["pair_improve_probability"],
                           "p_neutral": exact["external_evaluation"]["secondary_scores"].get("pair_neutral_probability"),
                           "p_worsen": exact["external_evaluation"]["secondary_scores"].get("pair_worsen_probability"),
                           "delta_p_active": exact["objective_delta"],
                           "qualified": exact["external_evaluation"]["qualified"],
                           "full_rank": next(i for i, item in enumerate(ranked, 1) if item["id"] == exact["id"]),
                           "post_gate_rank": next((i for i, item in enumerate(gated, 1)
                                                   if item["id"] == exact["id"]), None)},
                       "caution": "P(improve) is a frozen-model score, not calibrated abstention or a measured MIC."}
        probs = [float(item["external_evaluation"]["secondary_scores"]["pair_improve_probability"])
                 for item in ranked]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(probs, bins=20, range=(0, 1), color="#287e75")
        ax.axvline(0.7, color="#bd612a", linestyle="--", label="Illustrative 0.7")
        ax.set(xlim=(0, 1), xlabel="Frozen evaluator P(improve)", ylabel="Candidates", title="C7 candidate scores")
        ax.legend()
        fig.tight_layout()
        plot_path = output / "negative_case_c7" / "p_improve_distribution.png"
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, dpi=180)
        plt.close(fig)
    write_json(output / "negative_case_c7" / "search_results.json", c7_analysis)
    write_json(output / "negative_case_c7" / "pegylation_analysis.json",
               {key: c7_analysis.get(key) for key in ("status", "pegylation_candidate_count", "exact_pegylation")})
    csv_path = output / "abstention_analysis" / "all_cases_confidence.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    keys = ("case_id", "status", "total", "evaluated", "passed_gate", "gate_fraction",
            "top20_median_p_improve", "top20_max_p_improve", "post_gate_top20_median_p_improve",
            "post_gate_top1_p_improve", "post_gate_top1_below_0_7")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    return {"per_case": rows, "c7": c7_analysis}


def audit_v10_overlap(panel_path: Path, v10_root: Path, output: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq

    panel = json.loads(panel_path.read_text(encoding="utf-8"))["cases"]
    entities = pq.read_table(v10_root / "entity_modeling_table.parquet",
                             columns=["display_sequence", "parent_sequence", "source_split_label"]).to_pylist()
    mic = pq.read_table(v10_root / "mic_modeling_table.parquet",
                        columns=["pubmed_id", "source_split_label"]).to_pylist()
    external = pq.read_table(v10_root / "external_entity_registry.parquet",
                             columns=["source_doi", "external_split"]).to_pylist()
    pairs = pq.read_table(v10_root.parent / "connected_cv_v10" / "eligible_tier_a_pairs.parquet",
                          columns=["parent_sequence", "external_source_doi"]).to_pylist()
    rows = []
    for case in panel:
        doi = str(case.get("doi") or "").lower().strip()
        pmid = str(case.get("pmid") or "").strip()
        sequences = {case["scoring_input"][role]["seq"] for role in ("parent", "modified")}
        sequence_matches = [item for item in entities if item["display_sequence"] in sequences
                            or item["parent_sequence"] in sequences]
        rows.append({"case_id": case["case_id"], "doi": doi,
                     "parent_sequence": case["scoring_input"]["parent"]["seq"],
                     "entity_sequence_matches_by_split": dict(Counter(
                         item["source_split_label"] for item in sequence_matches)),
                     "source_doi_matches_external_registry": sum(
                         doi in str(item["source_doi"] or "").lower() for item in external) if doi else None,
                     "pmid_matches_v10_mic": sum(str(item["pubmed_id"] or "") == pmid for item in mic)
                     if pmid else None,
                     "eligible_pair_parent_sequence_matches": sum(
                         item["parent_sequence"] == case["scoring_input"]["parent"]["seq"] for item in pairs),
                     "eligible_pair_source_doi_matches": sum(
                         doi in str(item["external_source_doi"] or "").lower() for item in pairs)
                     if doi else None})
    result = {"status": "source_identifiers_checked_not_training_independence_proven",
              "entity_table_rows": len(entities), "mic_table_rows": len(mic),
              "external_registry_rows": len(external), "eligible_tier_a_pairs": len(pairs),
              "case_rows": rows,
              "limitations": "Sequence matches do not identify the same chemical modification. "
                             "Absence of a source DOI/PMID in these tables does not prove the source "
                             "was unseen by all training or runtime retrieval processes. The ZIP "
                             "contains precomputed endpoint predictions, not new blind feedback runs."}
    write_json(output / "independent_validation" / "v10_overlap_audit.json", result)
    return result


def audit_structure_fidelity(output: Path) -> dict[str, Any]:
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    structures = json.loads((output / "structure_verification" / "current_structures.json").read_text())
    rows = []
    for item in structures["cases"]:
        if item["case_id"] not in {"C4", "C6", "C7", "C8", "C10"}:
            continue
        parent = Chem.MolFromSmiles(item["parent_smiles"])
        modified = Chem.MolFromSmiles(item["modified_smiles"])
        parent_mass = Descriptors.MolWt(parent)
        modified_mass = Descriptors.MolWt(modified)
        rows.append({"case_id": item["case_id"], "current_formula": item["modified_formula"],
                     "parent_molecular_weight": round(parent_mass, 3),
                     "modified_molecular_weight": round(modified_mass, 3),
                     "mass_shift": round(modified_mass - parent_mass, 3),
                     "literature_modified_mass": 1872.3 if item["case_id"] == "C7" else "",
                     "status": "mass_mismatch_with_reported_value" if item["case_id"] == "C7"
                     else "primary_structure_not_verified"})
    path = output / "structure_verification" / "structure_comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "structure_verification" / "evaluator_impact.json",
               {"status": "not_run", "reason": "No independently verified replacement structures; "
                "a mass discrepancy alone does not specify the correct linkage or PEG length."})
    (output / "structure_verification" / "literature_references.md").write_text(
        "# Structure evidence\n\n"
        "C4: ACS J Med Chem DOI 10.1021/acs.jmedchem.4c02852 reports "
        "all-hydrocarbon stapling of Cecropin A; the CEC-2-9 position-specific "
        "supporting structure and stereochemistry have not been independently inspected.\n\n"
        "C6: DOI 10.3390/biom14060699 describes Mel-LX3 as the Leu13-to-Ahx "
        "substitution; exact terminal and stereochemical details are not independently verified.\n\n"
        "C7: Pharmaceutics DOI 10.3390/pharmaceutics15051391 Table 1 reports parent and "
        "PEG6 derivative masses of 1535.8 and 1872.3 g/mol and Scheme 1 places the "
        "carboxylated PEG6 at the N-terminal valine. "
        "The current compiler produces approximately 1535.959 and 1828.287 g/mol; "
        "the modified species differs by approximately 44.013 Da. This flags a proxy mismatch, "
        "but the checked text alone is not enough to infer the exact PEG/linker chemistry. "
        "Table 2 pairs the 16-to-32 microgram/mL MIC values for the same S. aureus MRSA0017 "
        "strain; the molar ratio is about 1.64, neutral by the stated twofold criterion. "
        "The C7 literature label is now neutral; fresh neutral searches are tracked separately.\n\n"
        "C8: DOI 10.1021/acs.jmedchem.0c00303 reports a cyclic derivative of "
        "IDR-1018. The code uses a Glu side-chain-to-N-terminal amide, not a "
        "head-to-tail cycle; assignment of this exact topology to the paper's C2 "
        "still needs verification against its primary structure diagram.\n\n"
        "C10: DOI 10.1021/acs.jmedchem.5c01258 reports N-terminal lipidation "
        "of buforin II; the precise BUFT-2C8 branched atom connectivity still "
        "needs verification against the paper's supporting diagrams.\n",
        encoding="utf-8")
    return {"cases": rows}


def audit_historical_ablation(roots: tuple[Path, Path], output: Path) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for run_number, root in enumerate(roots, 1):
        for case in load_manifest()["cases"]:
            if case["case_id"] == "C7":
                continue
            for method in ("baseline", "no_llm", "no_evaluator"):
                folder = root / "cases" / case["case_id"] / method
                if not (folder / "result.json").is_file() or not (folder / "evaluations.json").is_file():
                    rows.append({"run": run_number, "case_id": case["case_id"],
                                 "method": method, "status": "missing_historical_record"})
                    continue
                result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
                evaluation_pack = json.loads((folder / "evaluations.json").read_text(encoding="utf-8"))
                evaluations = evaluation_pack["evaluations"]
                proposals = result["proposals"]
                valid = [item for item in proposals if item["status"] == "VALID_UNIQUE"]
                slot_budget = int(result["proposal_budget"])
                if slot_budget != 100 or len(proposals) > slot_budget:
                    raise ValueError(f"historical ablation has invalid slot budget: {folder}")
                scored = [evaluations[item["candidate_id"]] for item in valid
                          if item["candidate_id"] in evaluations]
                types = {op["type"] for item in valid for op in item["normalized_operations"]}
                target = result.get("target") or {}
                rows.append({"run": run_number, "case_id": case["case_id"],
                             "method": method, "status": "analyzed", "slot_budget": slot_budget,
                             "filled_slots": len(proposals), "valid_unique": len(valid),
                             "scored_unique": len(scored),
                             "valid_yield_per_100": len(valid) / slot_budget,
                             "strict_improve_per_100": sum(
                                 item["effect_direction"] == "improve" for item in scored) / slot_budget,
                             "modification_type_coverage": len(types),
                             "target_first_proposal": target.get("first_proposal_index"),
                             "target_recall_at_25": bool(result["recall"]["recall_at_25"]),
                             "target_recall_at_100": bool(result["recall"]["recall_at_100"])})
    available = [row for row in rows if row["status"] == "analyzed"]
    aggregate = {}
    for method in ("baseline", "no_llm", "no_evaluator"):
        group = [row for row in available if row["method"] == method]
        aggregate[method] = {
            "observations": len(group), "mean_valid_yield_per_100": statistics.fmean(
                row["valid_yield_per_100"] for row in group) if group else None,
            "mean_strict_improve_per_100": statistics.fmean(
                row["strict_improve_per_100"] for row in group) if group else None,
            "target_recall_at_25": sum(row["target_recall_at_25"] for row in group),
            "target_recall_at_100": sum(row["target_recall_at_100"] for row in group),
        }
    result = {"status": "complete_historical_two_run_audit" if len(available) == 48
              else "incomplete_historical_records", "source_roots": [str(root) for root in roots],
              "per_case_run_method": rows, "aggregate": aggregate,
              "limitations": "Existing two-run fixed-slot ablation, not five new runs. no_llm is a "
                             "rule-based planner, not retrieval-only or random policy. All improvements "
                             "are frozen evaluator predictions, not measured MICs. Missing slots count "
                             "as zero yield; repetitions and cases are not independent samples."}
    target = output / "llm_contribution"
    write_json(target / "historical_ablation_summary.json", result)
    keys = ("run", "case_id", "method", "status", "slot_budget", "filled_slots",
            "valid_unique", "scored_unique",
            "valid_yield_per_100", "strict_improve_per_100", "modification_type_coverage",
            "target_first_proposal", "target_recall_at_25", "target_recall_at_100")
    with (target / "per_case_breakdown.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    if all(aggregate[name]["observations"] for name in ("baseline", "no_llm", "no_evaluator")):
        fig, ax = plt.subplots(figsize=(7, 4))
        names = ["baseline", "no_llm", "no_evaluator"]
        xs = range(3)
        ax.bar([x - 0.2 for x in xs], [aggregate[name]["mean_valid_yield_per_100"] for name in names],
               0.4, label="Valid / slot", color="#287e75")
        ax.bar([x + 0.2 for x in xs], [aggregate[name]["mean_strict_improve_per_100"] for name in names],
               0.4, label="Predicted improve / slot", color="#d28b37")
        ax.set_xticks(list(xs), names)
        ax.set_ylabel("Mean yield across available case-runs")
        ax.set_ylim(0, 1)
        ax.legend()
        fig.tight_layout()
        fig.savefig(target / "ablation_plot.png", dpi=180)
        plt.close(fig)
    return result


def audit_supplied_pools(output: Path, root: Path = ROOT) -> dict[str, Any]:
    """Compare supplied archived pools without relabeling rule planning as random sampling."""
    rows: list[dict[str, Any]] = []
    for case in load_manifest()["cases"]:
        case_id = case["case_id"]
        if case_id == "C7":
            continue  # The old pool optimized improve; neutral searches belong to a separate protocol.
        expected = _fingerprint(case["expected_operations"], case["parent_sequence"])
        agent = root / "outputs" / HISTORICAL_RANKING_STATES[case_id]
        if agent.is_file():
            state = json.loads(agent.read_text(encoding="utf-8"))
            candidates = state["candidates"]["candidates"]
            scored = [c for c in candidates if c.get("external_evaluation") is not None]
            rows.append({"case_id": case_id, "method": "dynamic_agent", "source": str(agent),
                         "status": "analyzed", "slots_filled": len(candidates),
                         "valid_unique": len(candidates), "scored_unique": len(scored),
                         "predicted_improve": sum(_pair_direction(c) == "improve" for c in scored),
                         "exact_edit_recall": any(_fingerprint(c["operations"], case["parent_sequence"])
                                                  == expected for c in candidates),
                         "edit_type_coverage": len({op["type"] for c in candidates
                                                    for op in c["operations"]})})
        for method, folder in (
            ("no_feedback", root / "outputs" / "planner_evaluator_ablation_8case" /
             "cases" / case_id / "no_evaluator"),
            ("rule_planner", root / "outputs" / "planner_evaluator_ablation_8case" /
             "cases" / case_id / "no_llm"),
            ("raw_llm", root / "outputs" / "proposal_comparison_100_strict_slots" /
             "cases" / case_id / "raw_llm"),
        ):
            result_path, eval_path = folder / "result.json", folder / "evaluations.json"
            if not result_path.is_file() or not eval_path.is_file():
                rows.append({"case_id": case_id, "method": method, "source": str(folder),
                             "status": "missing_inputs"})
                continue
            result = json.loads(result_path.read_text(encoding="utf-8"))
            evaluations = json.loads(eval_path.read_text(encoding="utf-8"))["evaluations"]
            proposals = result["proposals"]
            valid = [item for item in proposals if item["status"] == "VALID_UNIQUE"]
            scored = [evaluations[item["candidate_id"]] for item in valid
                      if item["candidate_id"] in evaluations]
            rows.append({"case_id": case_id, "method": method, "source": str(folder),
                         "status": "analyzed", "slots_filled": len(proposals),
                         "valid_unique": len(valid), "scored_unique": len(scored),
                         "predicted_improve": sum(item["effect_direction"] == "improve" for item in scored),
                         "exact_edit_recall": any(
                             _fingerprint(item["normalized_operations"], case["parent_sequence"]) == expected
                             for item in valid),
                         "edit_type_coverage": len({op["type"] for item in valid
                                                    for op in item["normalized_operations"]})})
    aggregates = {}
    for method in ("dynamic_agent", "no_feedback", "rule_planner", "raw_llm"):
        group = [row for row in rows if row["method"] == method and row["status"] == "analyzed"]
        aggregates[method] = {"cases": len(group),
                              "valid_unique_per_100_mean": statistics.fmean(
                                  row["valid_unique"] / 100 for row in group) if group else None,
                              "predicted_improve_per_100_mean": statistics.fmean(
                                  row["predicted_improve"] / 100 for row in group) if group else None,
                              "exact_edit_recall": sum(row["exact_edit_recall"] for row in group)}
    result = {"status": "complete" if all(item["cases"] == 8 for item in aggregates.values())
              else "incomplete_inputs", "rows": rows, "aggregate": aggregates,
              "limitations": "Different archived protocols and candidate pools, not matched-seed or "
                             "equal-cost randomized arms. no_llm is rule-based, not Registry-Random. "
                             "C7 excluded because the legacy pool optimized improve; neutral C7 is separate. "
                             "All predicted directions are frozen-evaluator outputs, not measured MIC."}
    target = output / "llm_contribution" / "supplied_pools"
    write_json(target / "method_comparison.json", result)
    with (target / "per_case_breakdown.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


def audit_encoder_batch_context(state_root: Path, output: Path) -> dict[str, Any]:
    from single_agent.state import StateStore
    from single_agent.tools.jiayifilter import (
        JiayiFilterConfig, JiayiFilterScreeningBackend, _prepare_entities,
    )

    case = next(item for item in load_manifest()["cases"] if item["case_id"] == "C7")
    state = StateStore.load(state_root / "single_agent_case7_100" / "final-state.json")
    expected = _fingerprint(case["expected_operations"], case["parent_sequence"])
    peg = next(item for item in state.candidates.candidates
               if _fingerprint(list(item.operations), case["parent_sequence"]) == expected)
    glyco = next(item for item in state.candidates.candidates
                 if any(op.get("type") == "GLYCOSYLATION" for op in item.operations))
    entities, _, _ = _prepare_entities(state, [peg, glyco])
    config = replace(JiayiFilterConfig.from_environment(), device="cpu")
    backend = JiayiFilterScreeningBackend(config)
    solo = backend.evaluate(state, [peg])[0]
    with_glyco = backend.evaluate(state, [peg, glyco])[0]
    historical = peg.external_evaluation
    key = "pair_improve_probability"
    result = {"status": "offline_batch_context_reproduced", "case_id": "C7",
              "peg_candidate_id": peg.id, "companion_candidate_id": glyco.id,
              "companion_operation": "GLYCOSYLATION",
              "isomeric_smiles_character_lengths": [len(item.smiles) for item in entities],
              "historical_p_improve": float(historical.secondary_scores[key]),
              "peg_alone_p_improve": float(solo["secondary_scores"][key]),
              "peg_with_companion_p_improve": float(with_glyco["secondary_scores"][key]),
              "historical_parent_active": float(historical.secondary_scores["parent_active_probability"]),
              "peg_alone_parent_active": float(solo["secondary_scores"]["parent_active_probability"]),
              "peg_with_companion_parent_active": float(
                  with_glyco["secondary_scores"]["parent_active_probability"]),
              "both_unqualified": not solo["qualified"] and not with_glyco["qualified"],
              "explanation": "The pinned PeptideCLM-2 mean_pool zeroes pad positions but divides "
                             "by padded batch length; the repository's training-feature builder "
                             "also length-sorts and batch-encodes. Do not change pooling without "
                             "checking feature provenance and retraining/validation."}
    write_json(output / "negative_case_c7" / "encoder_batch_context.json", result)
    return result


def summarize_repeats(repro_root: Path, output: Path,
                      *, excluded_cases: tuple[str, ...] = ()) -> dict[str, Any]:
    from single_agent.planner import PlannerConfig
    from single_agent.policy import PolicyController
    from single_agent.state import StateStore

    v2_policy = PolicyController(PlannerConfig(
        max_uncertainty=1.0, stagnation_limit=50,
        generate_budget=20, refine_budget=20, diversify_budget=20,
    ))
    included_cases = [case for case in load_manifest()["cases"]
                      if case["case_id"] not in excluded_cases]
    runs: list[dict[str, Any]] = []
    for run_id in (1, 2, 3):
        for case in included_cases:
            case_id = case["case_id"]
            path = repro_root / f"run{run_id}" / f"single_agent_case{case_id[1:]}_100" / "final-state.json"
            if not path.is_file():
                runs.append({"run": run_id, "case_id": case_id, "status": "missing_search_state",
                             "path": str(path)})
                continue
            fill_path = path.with_name("fill-summary.json")
            run_path = path.with_name("run-result.json")
            if not fill_path.is_file() and (not run_path.is_file() or not run_path.stat().st_size):
                runs.append({"run": run_id, "case_id": case_id, "status": "fill_not_completed",
                             "path": str(path)})
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            candidates = data["candidates"]["candidates"]
            fill = (json.loads(fill_path.read_text(encoding="utf-8")) if fill_path.is_file()
                    else {"final_candidate_count": len(candidates), "target_candidate_count": 100,
                          "status": json.loads(run_path.read_text(encoding="utf-8"))["status"]})
            policy = (v2_policy.evaluate(StateStore.load(path)) if run_path.is_file()
                      and data.get("schema_version") else None)
            stop_reason = (
                "Candidate target reached" if fill["status"] == "CANDIDATE_TARGET_REACHED"
                else "Planner step limit reached" if fill["status"] == "STEP_LIMIT_REACHED"
                else policy.terminal_reason if policy is not None else fill["status"]
            )
            remaining_budget = data.get("search", {}).get("budget", {})
            direction = data.get("task", {}).get("objective", {}).get("direction", "improve")
            if fill["final_candidate_count"] != len(candidates):
                runs.append({"run": run_id, "case_id": case_id, "status": "inconsistent_fill_count",
                             "path": str(path), "generated": len(candidates),
                             "fill_reported_count": fill["final_candidate_count"]})
                continue
            evaluated = [c for c in candidates if c.get("external_evaluation") is not None]
            expected = _fingerprint(case["expected_operations"], case["parent_sequence"])
            qualified = sum(c["external_evaluation"]["qualified"] for c in evaluated)
            directions = [_pair_direction(c) for c in evaluated]
            ranked = sorted(evaluated, key=lambda c: (-float(c["objective_delta"]), c["id"]))
            full_rank = next((i for i, c in enumerate(ranked, 1)
                              if _fingerprint(c["operations"], case["parent_sequence"]) == expected), None)
            gated = [c for c in ranked if c["external_evaluation"]["qualified"]]
            post_gate_rank = next((i for i, c in enumerate(gated, 1)
                                   if _fingerprint(c["operations"], case["parent_sequence"]) == expected), None)
            runs.append({"run": run_id, "case_id": case_id, "status": "analyzed",
                         "path": str(path), "generated": len(candidates), "evaluated": len(evaluated),
                         "seed": 41 + run_id if run_path.is_file() else None,
                         "objective_direction": direction,
                         "target_candidate_count": fill["target_candidate_count"],
                         "candidate_target_met": len(candidates) >= fill["target_candidate_count"],
                         "fill_status": fill["status"],
                         "stop_reason": stop_reason,
                         "remaining_iterations": remaining_budget.get("remaining_iterations"),
                         "remaining_tool_calls": remaining_budget.get("tool_calls_remaining"),
                         "proposal_slots_consumed": policy.dynamic_budget_allocation.get(
                             "consumed_slots") if policy is not None else None,
                         "qualified": qualified,
                         "strict_improve_yield_per_100_slots": sum(d == "improve" for d in directions) / 100,
                         "target_direction_yield_per_100_slots": sum(d == direction for d in directions) / 100,
                         "target_or_neutral_yield_per_100_slots": sum(
                             d in {direction, "neutral"} for d in directions) / 100,
                         "non_worsen_yield_per_100_slots": sum(d in {"improve", "neutral"}
                                                                 for d in directions) / 100,
                         "missing_pair_probabilities": directions.count(None),
                         "qualified_fraction_of_evaluated": qualified / len(evaluated) if evaluated else None,
                         "exact_recall": any(_fingerprint(c["operations"], case["parent_sequence"]) == expected
                                             for c in candidates),
                         "full_rank": full_rank, "post_gate_rank": post_gate_rank,
                         "full_recall_at_20": full_rank is not None and full_rank <= 20,
                         "full_recall_at_50": full_rank is not None and full_rank <= 50,
                         "post_gate_recall_at_20": post_gate_rank is not None and post_gate_rank <= 20,
                         "post_gate_recall_at_50": post_gate_rank is not None and post_gate_rank <= 50})
    variance = []
    for case in included_cases:
        valid = [row for row in runs if row["case_id"] == case["case_id"]
                 and row["status"] == "analyzed"]
        counts = [row["generated"] for row in valid]
        candidate_sets = [set(_fingerprint(candidate["operations"], case["parent_sequence"])
                              for candidate in json.loads(Path(row["path"]).read_text(encoding="utf-8"))
                              ["candidates"]["candidates"])
                          for row in valid]
        fractions = [row["qualified_fraction_of_evaluated"] for row in valid
                     if row["qualified_fraction_of_evaluated"] is not None]
        strict = [row["target_direction_yield_per_100_slots"] for row in valid]
        non_worsen = [row["non_worsen_yield_per_100_slots"] for row in valid]
        variance.append({"case_id": case["case_id"], "runs_available": len(valid),
                         "candidate_count_mean": statistics.fmean(counts) if counts else None,
                         "candidate_count_sample_sd": statistics.stdev(counts)
                         if len(counts) >= 2 else None,
                         "same_candidate_set_all_three_runs":
                         all(candidate_set == candidate_sets[0] for candidate_set in candidate_sets[1:])
                         if len(candidate_sets) == 3 else None,
                         "qualified_fraction_mean": statistics.fmean(fractions) if fractions else None,
                         "qualified_fraction_sample_sd": statistics.stdev(fractions)
                         if len(fractions) >= 2 else None,
                         "target_direction_yield_mean": statistics.fmean(strict) if strict else None,
                         "target_direction_yield_sample_sd": statistics.stdev(strict)
                         if len(strict) >= 2 else None,
                         "strict_improve_yield_mean": statistics.fmean(
                             row["strict_improve_yield_per_100_slots"] for row in valid) if valid else None,
                         "strict_improve_yield_sample_sd": statistics.stdev(
                             row["strict_improve_yield_per_100_slots"] for row in valid)
                         if len(valid) >= 2 else None,
                         "non_worsen_yield_mean": statistics.fmean(non_worsen) if non_worsen else None,
                         "non_worsen_yield_sample_sd": statistics.stdev(non_worsen)
                         if len(non_worsen) >= 2 else None})
    write_json(output / "reproducibility" / "all_runs_raw.json", runs)
    analyzed = [row for row in runs if row["status"] == "analyzed"]
    all_finished = len(analyzed) == len(runs)
    summary = {"status": ("complete" if all(row["candidate_target_met"] for row in analyzed)
                          else "complete_with_underfilled_pools") if all_finished else "incomplete_inputs",
               "excluded_cases": list(excluded_cases),
               "runs_available": len(analyzed), "required_runs": len(runs),
               "target_met_runs": sum(row["candidate_target_met"] for row in analyzed),
               "variance": variance,
               "note": "Run seeds are 42/43/44, so variance measures seed sensitivity, not same-seed "
                       "determinism. C7's corrected neutral objective/gate requires a separate "
                       "fresh search; historical pools must not be interpreted as neutral runs. "
                       "The existing 100-proposal-slot dynamic allocator "
                       "can stop a run before 100 valid unique candidates or the 50/150 ceilings; "
                       "stop_reason and remaining budgets must be reported. All yields use a "
                       "fixed 100-slot denominator and "
                       "are evaluator-based, not experimentally measured MIC improvement."}
    write_json(output / "reproducibility" / "summary_statistics.json", summary)
    write_json(output / "reproducibility" / "statistical_test.json",
               {"status": "not_applicable" if summary["status"] != "complete" else "not_computed",
                "reason": "No independent measured MIC outcomes or paired control runs were supplied."})
    with (output / "reproducibility" / "per_case_variance.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(variance[0]))
        writer.writeheader()
        writer.writerows(variance)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--state-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--repro-root", type=Path, default=ROOT / "outputs" / "reproducibility")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-batch-context", action="store_true",
                        help="Recompute C7 PEG with/without a companion using local frozen models")
    parser.add_argument("--exclude-c7-repeats", action="store_true",
                        help="Analyze 24 repetitions excluding C7; retain historical C7 audits separately")
    args = parser.parse_args()
    panel = audit_panel(args.panel, args.output)
    structures = audit_structures(args.output)
    fidelity = audit_structure_fidelity(args.output)
    ranks = compare_ranking(args.state_root, args.output)
    c7 = audit_c7(args.output)
    confidence = analyze_confidence(args.state_root, args.output)
    overlap = audit_v10_overlap(args.panel, ROOT / "jiayifilter" / "model_ready" / "repaired_v10", args.output)
    ablation = audit_historical_ablation((
        ROOT / "outputs" / "planner_evaluator_ablation_8case",
        ROOT / "outputs" / "planner_evaluator_ablation_8case_run2"), args.output)
    repeats = summarize_repeats(args.repro_root, args.output,
                                excluded_cases=("C7",) if args.exclude_c7_repeats else ())
    batch_context = audit_encoder_batch_context(args.state_root, args.output) if args.verify_batch_context else None
    print(json.dumps({"panel_endpoints": panel["endpoints"],
                      "compiled_structures": sum(row["status"].startswith("compiled") for row in structures["cases"]),
                      "rank_cases_analyzed": ranks["available_cases"],
                      "confidence_cases_analyzed": sum(row["status"] == "analyzed" for row in confidence["per_case"]),
                      "structure_comparisons": len(fidelity["cases"]),
                      "v10_overlap_cases": len(overlap["case_rows"]),
                      "historical_ablation_observations": sum(
                          group["observations"] for group in ablation["aggregate"].values()),
                      "repro_runs_available": repeats["runs_available"],
                      "encoder_batch_context": batch_context["status"] if batch_context else "not_requested",
                      "c7_conditional_label": c7["label_if_same_matched_endpoint"]}, indent=2))


if __name__ == "__main__":
    main()
