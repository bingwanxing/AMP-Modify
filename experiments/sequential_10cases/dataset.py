"""Prepare and audit the 10-case combined closed-pool dataset (Aurein 1.2 + v2)."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

from experiments.aurein_sequential.dataset import (
    CASE_ID as AUREIN_CASE_ID,
    DEFAULT_AUREIN_DIR,
    DEFAULT_JIAYIFILTER_DIR,
    DEFAULT_SEEDS,
    PAIR_DIRECTIONS,
    VARIANT_NAMES,
    _diff_single_residue,
    _parent_annotations,
    _word_match,
    sha256_file,
    write_json_atomic,
)
from single_agent.tools.amp import _sequence_descriptors
from smiles.compiler import CandidateStructureCompiler


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_V2_DIR = ROOT / "blind_feedback_benchmark_v2"
DEFAULT_V2_RUN_DIR = DEFAULT_V2_DIR / "runs" / "v2-20261112T061536Z-r3"

V2_FAMILY_MAP = {
    "P-754223da1bd4": ("F-backbone-2", "F-kr12"),
    "P-0d8b02209a13": ("F-backbone-2", "F-kr12"),
    "P-590e574ee270": ("F-backbone-3", "F-pep05"),
}


def rdkit_descriptors(smiles: str) -> dict[str, float | int]:
    """Compute deterministic 2D and stereochemical RDKit descriptors from isomeric SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid isomeric_smiles: {smiles}")
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    r_count = sum(1 for _, label in centers if label == "R")
    s_count = sum(1 for _, label in centers if label == "S")
    unassigned_count = sum(1 for _, label in centers if label == "?")
    return {
        "molecular_weight": round(float(Descriptors.MolWt(mol)), 2),
        "heavy_atom_count": int(mol.GetNumHeavyAtoms()),
        "ring_count": int(rdMolDescriptors.CalcNumRings(mol)),
        "tpsa": round(float(rdMolDescriptors.CalcTPSA(mol)), 2),
        "wildman_crippen_logp": round(float(Crippen.MolLogP(mol)), 3),
        "hbd": int(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": int(rdMolDescriptors.CalcNumHBA(mol)),
        "amide_bond_count": int(rdMolDescriptors.CalcNumAmideBonds(mol)),
        "chiral_centers_total": len(centers),
        "s_chiral_centers": s_count,
        "r_chiral_centers": r_count,
        "unassigned_chiral_centers": unassigned_count,
    }


def delta_vs_parent(cand_desc: Mapping[str, float | int], parent_desc: Mapping[str, float | int]) -> dict[str, float | int]:
    """Compute structural property shifts relative to the parent peptide."""
    return {
        "delta_mw": round(float(cand_desc["molecular_weight"]) - float(parent_desc["molecular_weight"]), 2),
        "delta_logp": round(float(cand_desc["wildman_crippen_logp"]) - float(parent_desc["wildman_crippen_logp"]), 3),
        "delta_tpsa": round(float(cand_desc["tpsa"]) - float(parent_desc["tpsa"]), 2),
        "delta_rings": int(cand_desc["ring_count"]) - int(parent_desc["ring_count"]),
        "delta_r_chiral_centers": int(cand_desc["r_chiral_centers"]) - int(parent_desc["r_chiral_centers"]),
    }


def sanitize_modification_class(raw_class: str) -> str:
    """Strip literature peptide names such as KR-12/KR12 from modification_class."""
    return re.sub(r"kr-?12", "monomer", raw_class, flags=re.IGNORECASE).strip()


def _opaque_candidate_id(case_id: str, isomeric_smiles: str) -> str:
    return "C-" + hashlib.sha256(f"seq10_v1:{case_id}:{isomeric_smiles}".encode("utf-8")).hexdigest()[:12]


def _direction_from_delta(delta_log2_mic: float) -> str:
    if delta_log2_mic <= -1.0:
        return "improve"
    if delta_log2_mic >= 1.0:
        return "worsen"
    return "neutral"


def _load_v2_truth_index(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    from blind_feedback_benchmark_v2.analyze_results import truth_index

    return truth_index(path)


def _verify_v2_scores(
    v2_dir: Path,
    v2_run_dir: Path,
    jiayifilter_dir: Path,
    cases: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, str]]:
    lock_path = v2_run_dir / "LOCKED.json"
    score_path = v2_run_dir / "private" / "evaluator_scores.json"
    route_path = v2_dir / "evaluator" / "fold_routes.json"
    oof_path = jiayifilter_dir / "checkpoints" / "Ours_v8" / "seed20260729" / "oof_pair_predictions.csv"

    for req in (lock_path, score_path, route_path, oof_path):
        if not req.is_file():
            raise FileNotFoundError(f"required v2 asset missing: {req}")

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if sha256_file(score_path) != lock["sha256"]["private/evaluator_scores.json"]:
        raise ValueError("v2 evaluator_scores.json SHA-256 does not match LOCKED.json")

    route_data = json.loads(route_path.read_text(encoding="utf-8"))
    routes = {item["case_id"]: item for item in route_data["case_routes"]}
    ckpt_hashes: dict[str, str] = {}
    for route in route_data["case_routes"]:
        ckpt = (v2_dir / route["checkpoint"]).resolve()
        if not ckpt.is_file() or sha256_file(ckpt) != route["checkpoint_sha256"]:
            raise ValueError(f"v2 routed checkpoint missing or hash mismatch: {ckpt}")
        ckpt_hashes[f"v2_fold{route['outer_test_fold']}_{ckpt.name}"] = route["checkpoint_sha256"]

    # Explicit non-truth column projection: never read delta_log2_MIC or actual_direction from OOF CSV.
    oof = pd.read_csv(
        oof_path,
        usecols=[
            "pair_id",
            "split",
            "target_family_head",
            "cv_fold",
            "pair_prob_improve",
            "pair_prob_neutral",
            "pair_prob_worsen",
        ],
    ).set_index("pair_id")

    scores = json.loads(score_path.read_text(encoding="utf-8"))["scores"]
    for case in cases:
        case_id = str(case["case_id"])
        route = routes[case_id]
        fold = int(route["outer_test_fold"])
        target_family = str(case["target_family"])
        for cand in case["candidates"]:
            key = f"{case_id}::{cand['candidate_id']}"
            entry = scores[key]
            if int(entry["outer_test_fold"]) != fold:
                raise ValueError(f"outer_test_fold mismatch for {key}")
            sub = oof.loc[entry["oof_pair_ids"]]
            if not (sub["split"] == "test").all():
                raise ValueError(f"non-test split row in {key}")
            if not (sub["cv_fold"] == fold).all():
                raise ValueError(f"cv_fold mismatch in {key}")
            if not (sub["target_family_head"] == target_family).all():
                raise ValueError(f"target_family_head mismatch in {key}")
            if (
                abs(float(sub["pair_prob_improve"].mean()) - float(entry["p_improve"])) > 1e-12
                or abs(float(sub["pair_prob_neutral"].mean()) - float(entry["p_neutral"])) > 1e-12
                or abs(float(sub["pair_prob_worsen"].mean()) - float(entry["p_worsen"])) > 1e-12
            ):
                raise ValueError(f"OOF CSV parity mismatch for {key}")

    return scores, ckpt_hashes


def audit_10case_no_leakage(
    planner_pools: Mapping[str, Any],
    evaluator_scores: Mapping[str, Mapping[str, Any]],
    aurein_blocklist: Mapping[str, Any],
) -> None:
    """Assert zero leakage of peptide names, citations, variant labels, or truth."""
    pool_text = json.dumps(planner_pools, ensure_ascii=False, sort_keys=True)
    pool_lower = pool_text.casefold()

    for forbidden_sub in (
        "aurein",
        "migon",
        "migoń",
        "kr-12",
        "kr12",
        "pep05",
        "gunasekera",
        "10.1007/",
        "10.3390/",
        "10.3389/",
        str(aurein_blocklist["doi_gold_paper"]).casefold(),
        *(str(item).casefold() for item in aurein_blocklist.get("publications", [])),
        *(str(item).casefold() for item in aurein_blocklist.get("pair_ids_all_held_out", [])),
        "actual_direction",
        "delta_log2",
        "parent_mic",
        "modified_mic",
        "mic_um",
        "ours_seed29",
        "oof_pair_ids",
    ):
        if forbidden_sub in pool_lower:
            raise AssertionError(f"forbidden marker leaked into planner_pools: {forbidden_sub}")

    for forbidden_word in (
        "mic",
        *(str(item) for item in aurein_blocklist.get("peptide_ids_parent_keep_mic", [])),
        *(str(item) for item in aurein_blocklist.get("peptide_ids_modified_dropped", [])),
        *VARIANT_NAMES,
    ):
        if _word_match(pool_text, forbidden_word):
            raise AssertionError(f"forbidden word leaked into planner_pools: {forbidden_word}")

    expected_eval_keys = {
        "case_id",
        "candidate_id",
        "p_improve",
        "p_neutral",
        "p_worsen",
        "objective_delta",
        "predicted_direction",
        "evaluator_mode",
    }
    for key, score_obj in evaluator_scores.items():
        if set(score_obj.keys()) != expected_eval_keys:
            raise AssertionError(f"unexpected keys in evaluator_scores[{key}]: {set(score_obj.keys())}")
    eval_text = json.dumps(evaluator_scores, ensure_ascii=False, sort_keys=True)
    if _word_match(eval_text, "mic") or any(_word_match(eval_text, v) for v in VARIANT_NAMES):
        raise AssertionError("truth word leaked into evaluator_scores")


def seed_case_orders(
    cases: Sequence[Mapping[str, Any]],
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> dict[str, list[str]]:
    """Compute deterministic per-(seed, case_id) candidate presentation orders."""
    orders: dict[str, list[str]] = {}
    for seed in seeds:
        for case in cases:
            cid_list = [cand["candidate_id"] for cand in case["candidates"]]
            case_id = str(case["case_id"])
            orders[f"{seed}:{case_id}"] = sorted(
                cid_list,
                key=lambda cid: (
                    hashlib.sha256(f"{seed}:{case_id}:{cid}".encode("utf-8")).hexdigest(),
                    cid,
                ),
            )
    return orders


def _build_aurein_case(
    aurein_dir: Path,
    jiayifilter_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, str], dict[str, Any]]:
    search_case = json.loads((aurein_dir / "search_case.json").read_text(encoding="utf-8"))
    blocklist = json.loads((aurein_dir / "holdout_blocklist.json").read_text(encoding="utf-8"))
    entero_path = aurein_dir / "gold" / "entero11.csv"

    ckpt_hashes: dict[str, str] = {}
    for fold in range(5):
        ckpt = aurein_dir / "checkpoints" / "Ours_v8" / "seed20260729" / "checkpoints" / f"fold{fold}_seed20260729.pt"
        default_ckpt = jiayifilter_dir / "checkpoints" / "Ours_v8" / "seed20260729" / "checkpoints" / f"fold{fold}_seed20260729.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Aurein holdout checkpoint missing: {ckpt}")
        h = sha256_file(ckpt)
        if default_ckpt.is_file() and h == sha256_file(default_ckpt):
            raise ValueError(f"Aurein checkpoint matches default checkpoint: {ckpt.name}")
        ckpt_hashes[f"aurein_{ckpt.name}"] = h

    parent_seq = str(search_case["source_sequence"])
    inherited_ops = [dict(op) for op in search_case["inherited_operations"]]
    compiler = CandidateStructureCompiler()
    parent_smiles = compiler.compile_operations(parent_seq, inherited_ops, max_operations=len(inherited_ops)).isomeric_smiles
    if parent_smiles != str(search_case["task"]["parent_chemical_context"]["isomeric_smiles"]):
        raise ValueError("Aurein compiled parent SMILES mismatch")

    parent_seq_desc = _sequence_descriptors(parent_seq)
    parent_rdkit = rdkit_descriptors(parent_smiles)
    parent_obj = {
        "sequence_anchor": parent_seq,
        "length": len(parent_seq),
        "termini": {
            "n_terminus": "FREE",
            "c_terminus": "AMIDATED",
            "inherited_operations": inherited_ops,
            "termini_context": (
                "Free N-terminus (+1 at pH 7) and inherited C-terminal amidation (neutralizes C-terminal "
                "carboxylate, adding +1 formal net charge relative to a free C-terminus; sidechain net charge "
                "is 0 from 2 cationic Lys and 2 anionic Asp/Glu residues)."
            ),
        },
        "isomeric_smiles": parent_smiles,
        "sequence_descriptors": parent_seq_desc,
        "sequence_annotations": _parent_annotations(parent_seq, parent_seq_desc),
        "rdkit_descriptors": parent_rdkit,
    }

    with entero_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 11:
        raise ValueError(f"expected 11 Aurein rows, found {len(rows)}")

    candidates: list[dict[str, Any]] = []
    scores_out: dict[str, dict[str, Any]] = {}
    truth_out: dict[str, dict[str, Any]] = {}
    seen_smiles: set[str] = set()

    for row in rows:
        mod_seq = str(row["modified_sequence"]).strip()
        pos = int(row["position"])
        from_res = str(row["from_residue"]).strip()
        to_res = str(row["to_residue"]).strip()
        diff = _diff_single_residue(parent_seq, mod_seq)
        if diff != (pos, from_res, to_res) or to_res != "A":
            raise ValueError(f"Aurein diff mismatch for {row['name']}")

        mod_smiles = compiler.compile_operations(mod_seq, inherited_ops, max_operations=len(inherited_ops)).isomeric_smiles
        if mod_smiles in seen_smiles:
            raise ValueError(f"duplicate SMILES in Aurein case: {mod_seq}")
        seen_smiles.add(mod_smiles)

        cid = _opaque_candidate_id(AUREIN_CASE_ID, mod_smiles)
        cand_rdkit = rdkit_descriptors(mod_smiles)
        candidates.append(
            {
                "candidate_id": cid,
                "modification_class": "canonical residue substitution",
                "sequence_anchor": parent_seq,
                "modified_sequence": mod_seq,
                "inherited_termini": "FREE_N_AMIDATED_C",
                "edit_summary": {
                    "operation_type": "CANONICAL_RESIDUE_SUBSTITUTION",
                    "position": pos,
                    "from_residue": from_res,
                    "to_residue": to_res,
                },
                "isomeric_smiles": mod_smiles,
                "sequence_descriptors": _sequence_descriptors(mod_seq),
                "rdkit_descriptors": cand_rdkit,
                "delta_vs_parent": delta_vs_parent(cand_rdkit, parent_rdkit),
            }
        )

        p_imp = float(row["ours_seed29_P_improve"])
        p_neu = float(row["ours_seed29_P_neutral"])
        p_wor = float(row["ours_seed29_P_worsen"])
        pred_dir = PAIR_DIRECTIONS[max(range(3), key=lambda idx: (p_imp, p_neu, p_wor)[idx])]
        if pred_dir != str(row["ours_seed29_pred"]).strip():
            raise ValueError(f"Aurein argmax mismatch for {row['name']}")
        score_key = f"{AUREIN_CASE_ID}::{cid}"
        scores_out[score_key] = {
            "case_id": AUREIN_CASE_ID,
            "candidate_id": cid,
            "p_improve": p_imp,
            "p_neutral": p_neu,
            "p_worsen": p_wor,
            "objective_delta": round(p_imp - p_wor, 6),
            "predicted_direction": pred_dir,
            "evaluator_mode": "star_holdout_5fold",
        }

        delta_log2 = float(row["delta_log2_MIC"])
        actual_dir = str(row["actual_direction"]).strip()
        if _direction_from_delta(delta_log2) != actual_dir:
            raise ValueError(f"Aurein direction rule mismatch for {row['name']}")
        truth_out[score_key] = {
            "case_id": AUREIN_CASE_ID,
            "candidate_id": cid,
            "orig_candidate_id": str(row["name"]).strip(),
            "display_label": str(row["name"]).strip(),
            "family_label": "F-aurein12",
            "delta_log2_mic": delta_log2,
            "minus_delta_log2_mic": -delta_log2,
            "actual_direction": actual_dir,
            "improved": actual_dir == "improve",
            "worsened": actual_dir == "worsen",
            "neutral": actual_dir == "neutral",
        }

    candidates.sort(key=lambda item: item["candidate_id"])
    case_obj = {
        "case_id": AUREIN_CASE_ID,
        "parent_id": "P-backbone-1",
        "parent_family_id": "F-backbone-1",
        "target_family": str(search_case["target_family"]),
        "objective": {"property": "antimicrobial_activity", "direction": "improve"},
        "parent": parent_obj,
        "candidates": candidates,
    }
    return case_obj, scores_out, truth_out, ckpt_hashes, blocklist


def prepare_10case_dataset(
    output_root: Path,
    *,
    aurein_dir: Path = DEFAULT_AUREIN_DIR,
    v2_dir: Path = DEFAULT_V2_DIR,
    v2_run_dir: Path = DEFAULT_V2_RUN_DIR,
    jiayifilter_dir: Path = DEFAULT_JIAYIFILTER_DIR,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Prepare and audit the unified 10-case dataset with separated evaluator and truth."""
    if any((output_root / name).exists() for name in ("LOCKED.json", "model_calls.jsonl", "planner_pools.json")):
        raise FileExistsError(f"refusing to overwrite existing experiment artifacts in {output_root}")

    aurein_case, aurein_scores, aurein_truth, aurein_ckpts, blocklist = _build_aurein_case(
        aurein_dir, jiayifilter_dir
    )

    v2_cases_raw = json.loads((v2_dir / "planner" / "cases.json").read_text(encoding="utf-8"))["cases"]
    v2_scores_raw, v2_ckpts = _verify_v2_scores(v2_dir, v2_run_dir, jiayifilter_dir, v2_cases_raw)
    v2_truth_raw = _load_v2_truth_index(v2_dir / "private" / "mic_truth.json")

    all_cases: list[dict[str, Any]] = [aurein_case]
    all_scores: dict[str, dict[str, Any]] = dict(aurein_scores)
    all_truth: dict[str, dict[str, Any]] = dict(aurein_truth)

    for raw_case in v2_cases_raw:
        case_id = str(raw_case["case_id"])
        parent_id = str(raw_case["parent_id"])
        parent_family_id, family_label = V2_FAMILY_MAP[parent_id]
        anchor = str(raw_case["parent"]["sequence_anchor"])
        parent_smiles = str(raw_case["parent"]["isomeric_smiles"])
        parent_seq_desc = _sequence_descriptors(anchor)
        parent_rdkit = rdkit_descriptors(parent_smiles)

        parent_obj = {
            "sequence_anchor": anchor,
            "length": len(anchor),
            "isomeric_smiles": parent_smiles,
            "sequence_descriptors": parent_seq_desc,
            "sequence_annotations": _parent_annotations(anchor, parent_seq_desc),
            "rdkit_descriptors": parent_rdkit,
        }

        candidates: list[dict[str, Any]] = []
        seen_smiles: set[str] = set()
        for raw_cand in raw_case["candidates"]:
            orig_cid = str(raw_cand["candidate_id"])
            cand_smiles = str(raw_cand["isomeric_smiles"])
            if cand_smiles in seen_smiles:
                raise ValueError(f"duplicate SMILES in {case_id}: {orig_cid}")
            seen_smiles.add(cand_smiles)

            mod_class = sanitize_modification_class(str(raw_cand["modification_class"]))
            cand_rdkit = rdkit_descriptors(cand_smiles)
            cid = _opaque_candidate_id(case_id, cand_smiles)
            candidates.append(
                {
                    "candidate_id": cid,
                    "modification_class": mod_class,
                    "sequence_anchor": str(raw_cand["sequence_anchor"]),
                    "isomeric_smiles": cand_smiles,
                    "rdkit_descriptors": cand_rdkit,
                    "delta_vs_parent": delta_vs_parent(cand_rdkit, parent_rdkit),
                }
            )

            v2_score = v2_scores_raw[f"{case_id}::{orig_cid}"]
            p_imp = float(v2_score["p_improve"])
            p_neu = float(v2_score["p_neutral"])
            p_wor = float(v2_score["p_worsen"])
            pred_dir = PAIR_DIRECTIONS[max(range(3), key=lambda idx: (p_imp, p_neu, p_wor)[idx])]
            score_key = f"{case_id}::{cid}"
            all_scores[score_key] = {
                "case_id": case_id,
                "candidate_id": cid,
                "p_improve": p_imp,
                "p_neutral": p_neu,
                "p_worsen": p_wor,
                "objective_delta": float(v2_score["objective_delta"]),
                "predicted_direction": pred_dir,
                "evaluator_mode": f"routed_outer_test_fold_{int(v2_score['outer_test_fold'])}",
            }

            t_rec = v2_truth_raw[(case_id, orig_cid)]
            delta_log2 = float(t_rec["delta_log2_mic"])
            actual_dir = _direction_from_delta(delta_log2)
            if (actual_dir == "improve") != bool(t_rec["improved"]):
                raise ValueError(f"v2 truth direction mismatch on {case_id}/{orig_cid}")
            all_truth[score_key] = {
                "case_id": case_id,
                "candidate_id": cid,
                "orig_candidate_id": orig_cid,
                "display_label": f"{orig_cid}:{mod_class}",
                "family_label": family_label,
                "delta_log2_mic": delta_log2,
                "minus_delta_log2_mic": -delta_log2,
                "actual_direction": actual_dir,
                "improved": actual_dir == "improve",
                "worsened": actual_dir == "worsen",
                "neutral": actual_dir == "neutral",
            }

        candidates.sort(key=lambda item: item["candidate_id"])
        all_cases.append(
            {
                "case_id": case_id,
                "parent_id": parent_id,
                "parent_family_id": parent_family_id,
                "target_family": str(raw_case["target_family"]),
                "objective": {"property": "antimicrobial_activity", "direction": "improve"},
                "parent": parent_obj,
                "candidates": candidates,
            }
        )

    all_cases.sort(key=lambda item: item["case_id"])
    planner_pools = {
        "benchmark_id": "ampmodify_sequential_10cases_v1",
        "cases": all_cases,
    }

    audit_10case_no_leakage(planner_pools, all_scores, blocklist)

    output_root.mkdir(parents=True, exist_ok=True)
    private_dir = output_root / "private"
    private_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    private_dir.chmod(0o700)

    pools_path = output_root / "planner_pools.json"
    eval_path = private_dir / "evaluator_scores.json"
    truth_path = private_dir / "mic_truth.json"

    write_json_atomic(pools_path, planner_pools)
    write_json_atomic(eval_path, {"benchmark_id": "ampmodify_sequential_10cases_v1", "scores": all_scores}, private=True)
    write_json_atomic(truth_path, {"benchmark_id": "ampmodify_sequential_10cases_v1", "truth": all_truth}, private=True)

    orders = seed_case_orders(all_cases, seeds=seeds)
    return {
        "case_count": len(all_cases),
        "total_candidates": sum(len(c["candidates"]) for c in all_cases),
        "orders": orders,
        "checkpoints_sha256": {**aurein_ckpts, **v2_ckpts},
        "blocklist_sha256": sha256_file(aurein_dir / "holdout_blocklist.json"),
        "pools_sha256": sha256_file(pools_path),
        "evaluator_score_sha256": sha256_file(eval_path),
    }
