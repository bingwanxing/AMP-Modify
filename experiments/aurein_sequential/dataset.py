"""Prepare and audit the leakage-isolated Aurein 1.2 closed-pool sequential dataset."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from single_agent.tools.amp import _sequence_descriptors, _stable_id
from smiles.compiler import CandidateStructureCompiler


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUREIN_DIR = ROOT / "extra_data" / "aurein"
DEFAULT_JIAYIFILTER_DIR = ROOT / "jiayifilter"
CASE_ID = "CASE-ENTERO-SEQ11"
DEFAULT_SEEDS = (42, 43, 44)
PAIR_DIRECTIONS = ("improve", "neutral", "worsen")
VARIANT_NAMES = ("D4A", "E11A", "F3A", "F13A", "G1A", "I5A", "I6A", "I9A", "K8A", "L2A", "S12A", "K7A")


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, value: Any, *, private: bool = False) -> None:
    """Write formatted JSON atomically, restricting permissions for private artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if private:
        tmp_path.chmod(0o600)
    tmp_path.replace(path)
    if private:
        path.chmod(0o600)


def _parent_annotations(sequence: str, descriptors: Mapping[str, float | int]) -> list[dict[str, Any]]:
    annotations: list[dict[str, Any]] = []
    if float(descriptors["net_charge_ph7_approx"]) < 2.0:
        annotations.append(
            {
                "id": _stable_id("annotation", sequence, "low_charge"),
                "region": "WHOLE_SEQUENCE",
                "feature": "low_cationic_charge_for_amp_baseline",
                "confidence": 0.8,
            }
        )
    if float(descriptors["hydrophobic_fraction"]) > 0.6:
        annotations.append(
            {
                "id": _stable_id("annotation", sequence, "high_hydrophobicity"),
                "region": "WHOLE_SEQUENCE",
                "feature": "high_hydrophobic_fraction_requires_safety_attention",
                "confidence": 0.75,
            }
        )
    return annotations


def _diff_single_residue(parent_seq: str, modified_seq: str) -> tuple[int, str, str]:
    diffs = [
        (idx + 1, p_res, m_res)
        for idx, (p_res, m_res) in enumerate(zip(parent_seq, modified_seq, strict=True))
        if p_res != m_res
    ]
    if len(diffs) != 1:
        raise ValueError(f"expected single-residue difference, got {len(diffs)}: {parent_seq} vs {modified_seq}")
    return diffs[0]


def _word_match(text: str, marker: str) -> bool:
    return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(marker)}(?![A-Za-z0-9])", text, flags=re.IGNORECASE))


def audit_no_leakage(
    planner_pool: Mapping[str, Any],
    blocklist: Mapping[str, Any],
    evaluator_scores: Mapping[str, Any],
    variant_names: Sequence[str] = VARIANT_NAMES,
) -> None:
    """Fail if any gold truth, literature metadata, or raw variant labels leak."""
    pool_text = json.dumps(planner_pool, ensure_ascii=False, sort_keys=True)
    pool_lower = pool_text.casefold()

    for forbidden_sub in (
        "aurein",
        "migon",
        "migoń",
        str(blocklist["doi_gold_paper"]).casefold(),
        *(str(item).casefold() for item in blocklist.get("publications", [])),
        *(str(item).casefold() for item in blocklist.get("pair_ids_all_held_out", [])),
        "actual_direction",
        "ours_seed29",
        "delta_log2",
        "parent_mic",
        "modified_mic",
        "mic_um",
    ):
        if forbidden_sub in pool_lower:
            raise AssertionError(f"forbidden marker leaked into planner_pool: {forbidden_sub}")

    for forbidden_word in (
        "mic",
        *(str(item) for item in blocklist.get("peptide_ids_parent_keep_mic", [])),
        *(str(item) for item in blocklist.get("peptide_ids_modified_dropped", [])),
        *variant_names,
    ):
        if _word_match(pool_text, forbidden_word):
            raise AssertionError(f"forbidden word leaked into planner_pool: {forbidden_word}")

    eval_text = json.dumps(evaluator_scores, ensure_ascii=False, sort_keys=True)
    eval_lower = eval_text.casefold()
    for forbidden_sub in ("actual_direction", "delta_log2", "parent_mic", "modified_mic", "mic_um"):
        if forbidden_sub in eval_lower:
            raise AssertionError(f"truth marker leaked into evaluator_scores: {forbidden_sub}")
    for forbidden_word in ("mic", *variant_names):
        if _word_match(eval_text, forbidden_word):
            raise AssertionError(f"truth word leaked into evaluator_scores: {forbidden_word}")


def seed_candidate_orders(
    candidate_ids: Sequence[str],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    case_id: str = CASE_ID,
) -> dict[str, list[str]]:
    """Compute deterministic per-seed presentation orders independent of CSV row order."""
    orders: dict[str, list[str]] = {}
    for seed in seeds:
        ordered = sorted(
            candidate_ids,
            key=lambda cid: (
                hashlib.sha256(f"{seed}:{case_id}:{cid}".encode("utf-8")).hexdigest(),
                cid,
            ),
        )
        orders[str(seed)] = ordered
    return orders


def prepare_dataset(
    output_root: Path,
    *,
    aurein_dir: Path = DEFAULT_AUREIN_DIR,
    jiayifilter_dir: Path = DEFAULT_JIAYIFILTER_DIR,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Validate Aurein assets and write separated public, evaluator, and truth files."""
    if any((output_root / name).exists() for name in ("LOCKED.json", "model_calls.jsonl", "planner_pool.json")):
        raise FileExistsError(f"refusing to overwrite existing experiment artifacts in {output_root}")

    search_case_path = aurein_dir / "search_case.json"
    blocklist_path = aurein_dir / "holdout_blocklist.json"
    entero_path = aurein_dir / "gold" / "entero11.csv"
    for req in (search_case_path, blocklist_path, entero_path):
        if not req.is_file():
            raise FileNotFoundError(f"required Aurein asset missing: {req}")

    holdout_checkpoints: dict[str, str] = {}
    for fold in range(5):
        ckpt = aurein_dir / "checkpoints" / "Ours_v8" / "seed20260729" / "checkpoints" / f"fold{fold}_seed20260729.pt"
        default_ckpt = jiayifilter_dir / "checkpoints" / "Ours_v8" / "seed20260729" / "checkpoints" / f"fold{fold}_seed20260729.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Aurein star-holdout checkpoint missing: {ckpt}")
        ckpt_hash = sha256_file(ckpt)
        if default_ckpt.is_file() and ckpt_hash == sha256_file(default_ckpt):
            raise ValueError(f"Aurein checkpoint matches default jiayifilter checkpoint: {ckpt.name}")
        holdout_checkpoints[ckpt.name] = ckpt_hash

    search_case = json.loads(search_case_path.read_text(encoding="utf-8"))
    blocklist = json.loads(blocklist_path.read_text(encoding="utf-8"))
    parent_seq = str(search_case["source_sequence"])
    inherited_ops = [dict(op) for op in search_case["inherited_operations"]]

    compiler = CandidateStructureCompiler()
    parent_compiled = compiler.compile_operations(parent_seq, inherited_ops, max_operations=len(inherited_ops))
    expected_parent_smiles = str(search_case["task"]["parent_chemical_context"]["isomeric_smiles"])
    if parent_compiled.isomeric_smiles != expected_parent_smiles:
        raise ValueError("compiled parent isomeric_smiles does not match search_case.json")

    parent_descriptors = _sequence_descriptors(parent_seq)
    parent_annotations = _parent_annotations(parent_seq, parent_descriptors)

    with entero_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 11:
        raise ValueError(f"expected 11 rows in entero11.csv, found {len(rows)}")

    candidates: list[dict[str, Any]] = []
    evaluator_scores: dict[str, dict[str, Any]] = {}
    mic_truth: dict[str, dict[str, Any]] = {}
    seen_seqs: set[str] = set()
    seen_smiles: set[str] = set()

    for row in rows:
        mod_seq = str(row["modified_sequence"]).strip()
        if len(mod_seq) != 13 or mod_seq in seen_seqs:
            raise ValueError(f"invalid or duplicate modified_sequence: {mod_seq}")
        seen_seqs.add(mod_seq)

        pos = int(row["position"])
        from_res = str(row["from_residue"]).strip()
        to_res = str(row["to_residue"]).strip()
        diff_pos, diff_from, diff_to = _diff_single_residue(parent_seq, mod_seq)
        if (pos, from_res, to_res) != (diff_pos, diff_from, diff_to) or to_res != "A":
            raise ValueError(f"residue diff mismatch for {row['name']}: {(pos, from_res, to_res)} vs {(diff_pos, diff_from, diff_to)}")

        compiled = compiler.compile_operations(mod_seq, inherited_ops, max_operations=len(inherited_ops))
        mod_smiles = compiled.isomeric_smiles
        if mod_smiles in seen_smiles:
            raise ValueError(f"duplicate compiled candidate SMILES for {mod_seq}")
        seen_smiles.add(mod_smiles)

        cid = "C-" + hashlib.sha256(f"aurein_seq_v1:{mod_seq}:{mod_smiles}".encode("utf-8")).hexdigest()[:12]
        candidates.append(
            {
                "candidate_id": cid,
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
            }
        )

        p_imp = float(row["ours_seed29_P_improve"])
        p_neu = float(row["ours_seed29_P_neutral"])
        p_wor = float(row["ours_seed29_P_worsen"])
        if abs((p_imp + p_neu + p_wor) - 1.0) > 0.002:
            raise ValueError(f"probabilities do not sum to 1.0 for {row['name']}: {(p_imp, p_neu, p_wor)}")
        pred_dir = PAIR_DIRECTIONS[max(range(3), key=lambda idx: (p_imp, p_neu, p_wor)[idx])]
        if pred_dir != str(row["ours_seed29_pred"]).strip():
            raise ValueError(f"argmax direction mismatch for {row['name']}: {pred_dir} vs {row['ours_seed29_pred']}")

        evaluator_scores[cid] = {
            "candidate_id": cid,
            "p_improve": p_imp,
            "p_neutral": p_neu,
            "p_worsen": p_wor,
            "objective_delta": round(p_imp - p_wor, 6),
            "predicted_direction": pred_dir,
        }

        actual_dir = str(row["actual_direction"]).strip()
        delta_log2 = float(row["delta_log2_MIC"])
        mic_truth[cid] = {
            "candidate_id": cid,
            "variant_name": str(row["name"]).strip(),
            "peptide_id": int(row["peptide_id"]),
            "pair_id": str(row["pair_id"]).strip(),
            "position": pos,
            "from_residue": from_res,
            "to_residue": to_res,
            "modified_sequence": mod_seq,
            "parent_mic_uM": float(row["parent_mic_uM"]),
            "modified_mic_uM": float(row["modified_mic_uM"]),
            "delta_log2_mic": delta_log2,
            "minus_delta_log2_mic": -delta_log2,
            "actual_direction": actual_dir,
            "improved": actual_dir == "improve",
            "worsened": actual_dir == "worsen",
            "neutral": actual_dir == "neutral",
            "label_fragile": str(row["label_fragile"]).strip() == "True",
        }

    candidates.sort(key=lambda item: item["candidate_id"])
    planner_pool = {
        "case_id": CASE_ID,
        "target_family": str(search_case["target_family"]),
        "objective": {
            "property": "antimicrobial_activity",
            "direction": "improve",
        },
        "parent": {
            "sequence": parent_seq,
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
            "isomeric_smiles": parent_compiled.isomeric_smiles,
            "sequence_descriptors": parent_descriptors,
            "sequence_annotations": parent_annotations,
        },
        "candidates": candidates,
    }

    audit_no_leakage(planner_pool, blocklist, evaluator_scores)

    output_root.mkdir(parents=True, exist_ok=True)
    private_dir = output_root / "private"
    private_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    private_dir.chmod(0o700)

    pool_path = output_root / "planner_pool.json"
    eval_path = private_dir / "evaluator_scores.json"
    truth_path = private_dir / "mic_truth.json"

    write_json_atomic(pool_path, planner_pool)
    write_json_atomic(eval_path, {"case_id": CASE_ID, "scores": evaluator_scores}, private=True)
    write_json_atomic(truth_path, {"case_id": CASE_ID, "truth": mic_truth}, private=True)

    orders = seed_candidate_orders([item["candidate_id"] for item in candidates], seeds=seeds)
    return {
        "case_id": CASE_ID,
        "candidate_count": len(candidates),
        "orders": orders,
        "holdout_checkpoints": holdout_checkpoints,
        "blocklist_sha256": sha256_file(blocklist_path),
        "pool_sha256": sha256_file(pool_path),
        "evaluator_score_sha256": sha256_file(eval_path),
    }
