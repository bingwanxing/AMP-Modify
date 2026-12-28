#!/usr/bin/env python3
"""Build the leakage-audited blind-feedback dataset from v1 and Ours-v8 artifacts.

Only identifier, structure, feature, and split columns are read from Parquet.
The private truth file is copied byte-for-byte and is never deserialized.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "blind_feedback_benchmark_v1"
OUTPUT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "jiayifilter"
SEED = 20260729
METHOD_ID = "cmp06_v8"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def scalar(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unique_entity(smiles: str, by_smiles: dict[str, list[dict[str, Any]]], entity_id: str) -> dict[str, Any]:
    matches = by_smiles.get(smiles, [])
    if len(matches) != 1:
        raise ValueError(f"{entity_id}: expected one exact structure match, found {len(matches)}")
    return matches[0]


def statuses(frame: pd.DataFrame, id_column: str, entity_key: str) -> set[str]:
    values = frame.loc[frame[id_column].eq(entity_key), "split"].dropna().astype(str)
    return set(values)


def main() -> None:
    generated = [OUTPUT / "planner", OUTPUT / "evaluator", OUTPUT / "private", OUTPUT / "MANIFEST.json"]
    if any(path.exists() for path in generated):
        raise SystemExit("v2 data already exists; refusing to overwrite generated artifacts")

    cases_payload = read_json(SOURCE / "planner" / "cases.json")
    source_entities = read_json(SOURCE / "evaluator" / "entities.json")
    cases = cases_payload["cases"]
    entities = source_entities["entities"]
    if not cases or not entities:
        raise ValueError("source benchmark is empty")

    feature_keys = sorted(next(iter(entities.values()))["archived_event_features"])
    if any(sorted(item["archived_event_features"]) != feature_keys for item in entities.values()):
        raise ValueError("source evaluator entities have inconsistent event-feature schemas")

    # Explicit column projections keep all MIC, toxicity, and outcome columns unread.
    model_entities = pd.read_parquet(
        MODEL_ROOT / "model_ready" / "repaired_v10" / "entity_modeling_table.parquet",
        columns=["peptide_id", "chemical_entity_key", "representative_isomeric_smiles"],
    )
    by_smiles: dict[str, list[dict[str, Any]]] = {}
    for row in model_entities.dropna(subset=["representative_isomeric_smiles"]).to_dict("records"):
        by_smiles.setdefault(row["representative_isomeric_smiles"], []).append(row)

    event_table = pd.read_parquet(
        MODEL_ROOT / "model_ready" / "repaired_v10" / "modification_event_features.parquet",
        columns=["peptide_id", *feature_keys],
    )
    if event_table["peptide_id"].duplicated().any():
        raise ValueError("event feature table has duplicate peptide_id values")
    event_table = event_table.set_index("peptide_id")

    rebuilt_entities = copy.deepcopy(source_entities)
    rebuilt_entities["dataset_id"] = "ampmodify_blind_feedback_benchmark_v2"
    rebuilt_entities["feature_source"] = (
        "jiayifilter/model_ready/repaired_v10/modification_event_features.parquet; "
        "joined by exact isomeric_smiles to entity_modeling_table"
    )
    feature_mismatches = 0
    for entity_id, item in rebuilt_entities["entities"].items():
        model_entity = unique_entity(item["isomeric_smiles"], by_smiles, entity_id)
        peptide_id = int(model_entity["peptide_id"])
        if peptide_id not in event_table.index:
            raise ValueError(f"{entity_id}: no v10 modification-event feature row")
        rebuilt = {key: scalar(event_table.loc[peptide_id, key]) for key in feature_keys}
        previous = {key: scalar(value) for key, value in item["archived_event_features"].items()}
        if rebuilt != previous:
            feature_mismatches += 1
        item["archived_event_features"] = rebuilt

    pair_folds: list[pd.DataFrame] = []
    entity_folds: list[pd.DataFrame] = []
    for fold in range(5):
        fold_root = MODEL_ROOT / "model_ready" / "connected_cv_v10" / "primary" / f"fold_{fold}"
        pair_folds.append(
            pd.read_parquet(
                fold_root / "splits" / "pair_parent_family_split.parquet",
                columns=["parent_entity", "modified_entity", "split"],
            )
        )
        entity_folds.append(
            pd.read_parquet(
                fold_root / "splits" / "entity_parent_family_split.parquet",
                columns=["chemical_entity_key", "split"],
            )
        )

    routes: list[dict[str, Any]] = []
    all_candidate_ids: set[str] = set()
    fold_counts: Counter[int] = Counter()
    for case in cases:
        parent_id = case["parent_id"]
        if parent_id not in entities:
            raise ValueError(f"{case['case_id']}: parent missing from evaluator entities")
        parent_record = entities[parent_id]
        parent_model = unique_entity(parent_record["isomeric_smiles"], by_smiles, parent_id)
        parent_key = str(parent_model["chemical_entity_key"])

        candidate_records: list[tuple[str, str]] = []
        case_candidate_ids: set[str] = set()
        for candidate in case["candidates"]:
            candidate_id = candidate["candidate_id"]
            if candidate_id in case_candidate_ids:
                raise ValueError(f"duplicate candidate_id within {case['case_id']}: {candidate_id}")
            case_candidate_ids.add(candidate_id)
            all_candidate_ids.add(candidate_id)
            archived = entities.get(candidate_id)
            if archived is None or archived["isomeric_smiles"] != candidate["isomeric_smiles"]:
                raise ValueError(f"{candidate_id}: planner/evaluator structure mismatch")
            model_candidate = unique_entity(candidate["isomeric_smiles"], by_smiles, candidate_id)
            candidate_records.append((candidate_id, str(model_candidate["chemical_entity_key"])))

        valid_folds: list[int] = []
        for fold in range(5):
            entity_split = entity_folds[fold]
            pair_split = pair_folds[fold]
            parent_is_test = statuses(entity_split, "chemical_entity_key", parent_key) == {"test"}
            if not parent_is_test:
                continue
            all_pairs_test = True
            for _, modified_key in candidate_records:
                modified_is_test = statuses(entity_split, "chemical_entity_key", modified_key) == {"test"}
                pair_is_test = pair_split.loc[
                    pair_split["parent_entity"].eq(parent_key)
                    & pair_split["modified_entity"].eq(modified_key),
                    "split",
                ].dropna().astype(str)
                if not modified_is_test or set(pair_is_test) != {"test"}:
                    all_pairs_test = False
                    break
            if all_pairs_test:
                valid_folds.append(fold)

        if len(valid_folds) != 1:
            raise ValueError(f"{case['case_id']}: expected one joint held-out fold, found {valid_folds}")
        fold = valid_folds[0]
        checkpoint = MODEL_ROOT / "checkpoints" / "Ours_v8" / f"seed{SEED}" / "checkpoints" / f"fold{fold}_seed{SEED}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        fold_counts[fold] += 1
        routes.append(
            {
                "case_id": case["case_id"],
                "outer_test_fold": fold,
                "candidate_count": len(candidate_records),
                "candidate_ids": [candidate_id for candidate_id, _ in candidate_records],
                "checkpoint": os.path.relpath(checkpoint, OUTPUT),
                "checkpoint_sha256": sha256(checkpoint),
                "eligibility": "parent, each modified entity, and each matching pair are test-only in this fold",
            }
        )

    expected_candidates = sum(len(case["candidates"]) for case in cases)
    if len(entities) != 40 or expected_candidates != 97 or len(cases) != 9 or len(all_candidate_ids) != 37:
        raise ValueError("source counts differ from the frozen blind-feedback design")

    cases_payload["dataset_id"] = "ampmodify_blind_feedback_benchmark_v2"
    route_payload = {
        "dataset_id": "ampmodify_blind_feedback_benchmark_v2",
        "evaluator": "Ours-v8 Table B binary",
        "method_id": METHOD_ID,
        "seed": SEED,
        "training_data": "jiayifilter/model_ready/repaired_v10",
        "fold_protocol": "jiayifilter/model_ready/connected_cv_v10/primary, 5-fold",
        "routing_strategy": "one outer-test checkpoint per case; no five-fold averaging",
        "case_routes": routes,
        "audit": {
            "case_count": len(cases),
            "candidate_count": expected_candidates,
            "unique_variant_count": len(all_candidate_ids),
            "entity_count": len(entities),
            "cases_by_outer_test_fold": {str(key): fold_counts[key] for key in sorted(fold_counts)},
            "entities_with_regenerated_v10_event_features": len(entities),
            "entities_whose_old_v1_event_features_differed": feature_mismatches,
        },
    }

    write_json(OUTPUT / "planner" / "cases.json", cases_payload)
    write_json(OUTPUT / "evaluator" / "entities.json", rebuilt_entities)
    write_json(OUTPUT / "evaluator" / "fold_routes.json", route_payload)

    # Preserve the private answers exactly; do not parse, print, or summarize their contents.
    truth_source = SOURCE / "private" / "mic_truth.json"
    truth_target = OUTPUT / "private" / "mic_truth.json"
    truth_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(truth_source, truth_target)
    (OUTPUT / "private" / "README.md").write_text(
        "# Sealed Truth\n\n"
        "`mic_truth.json` is copied byte-for-byte from benchmark v1. Keep this directory outside all planner and evaluator runtime mounts. "
        "Join it to locked selections only in the post-run analysis process. The dataset builder does not deserialize it.\n",
        encoding="utf-8",
    )

    manifest = {
        "dataset_id": "ampmodify_blind_feedback_benchmark_v2",
        "derived_from": "ampmodify_blind_feedback_benchmark_v1",
        "model": "Ours-v8 / cmp06_v8 / Table B binary / seed 20260729",
        "data_lineage": {
            "tables": "jiayifilter/model_ready/repaired_v10",
            "folds": "jiayifilter/model_ready/connected_cv_v10",
        },
        "counts": {
            "cases": len(cases),
            "candidate_measurements": expected_candidates,
            "unique_variants": len(all_candidate_ids),
            "entities": len(entities),
        },
        "fold_routing": "per-case outer-test fold; fold-specific checkpoint hashes are in evaluator/fold_routes.json",
        "features": {
            "source": "repaired_v10/modification_event_features.parquet",
            "feature_count": len(feature_keys),
            "regenerated_entity_count": len(entities),
            "v1_feature_mismatch_entity_count": feature_mismatches,
        },
        "truth": "opaque byte-for-byte copy; not deserialized by the builder",
        "execution_status": "dataset prepared; evaluator predictions and planner experiment not run",
    }
    write_json(OUTPUT / "MANIFEST.json", manifest)

    print(
        json.dumps(
            {
                "dataset_id": manifest["dataset_id"],
                "cases": len(cases),
                "candidates": expected_candidates,
                "unique_variants": len(all_candidate_ids),
                "entities": len(entities),
                "case_folds": {str(key): fold_counts[key] for key in sorted(fold_counts)},
                "v1_event_feature_mismatch_entities": feature_mismatches,
                "private_truth": "copied opaquely; contents not read",
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
