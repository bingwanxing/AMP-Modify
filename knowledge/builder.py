"""Build the versioned V6 matched-pair SQLite artifact and audit reports."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import statistics
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from generation.validator import GenerationRuleValidator, LocalSchemaValidator, canonical_json
from knowledge.leakage import clustered_leakage_matches
from knowledge.mapping import (
    MappingResult,
    canonical_sequence,
    canonical_signature,
    map_dbaasp_row,
    map_supplement_row,
)
from knowledge.xlsx import iter_sheet_rows


BUILDER_VERSION = "1.0.0"
EFFECT_DEFINITION_VERSION = "1.0.0"
RETRIEVAL_FEATURE_VERSION = "1.0.0"
SUPPLEMENT_MAPPING_VERSION = "1.0.0"
EXPECTED_SNAPSHOTS = {
    "amp_modification_train_v6.xlsx": "bd92c488f51f0e3ee38b44f1f6d261cddf74b8f1a1beac374450dbf5f9964795",
    "amp_modification_validation_v6.xlsx": "7e09314dbc2e468ee1b3300f905f92ecb6ec3864c0441f60fb8801ba946453a9",
    "amp_modification_test_v6.xlsx": "493ebbc09ba83db50cf14de6398d61e15b6b45ba19b6c0bb36e81c90be469b33",
}
SPLIT_BY_NAME = {
    "amp_modification_train_v6.xlsx": "train",
    "amp_modification_validation_v6.xlsx": "validation",
    "amp_modification_test_v6.xlsx": "test",
}
SCHEMA_ROOT = Path(__file__).resolve().parent / "schemas"
CARD_SCHEMA = SCHEMA_ROOT / "evidence-card.schema.json"


SCHEMA_SQL = """
CREATE TABLE knowledge_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE source_records (
    source_kind TEXT NOT NULL,
    source_collection TEXT NOT NULL,
    source_record_id TEXT NOT NULL,
    split TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    PRIMARY KEY (source_kind, source_collection, source_record_id)
);
CREATE TABLE chemical_pairs (
    chemical_pair_id TEXT PRIMARY KEY,
    parent_entity_id TEXT,
    modified_entity_id TEXT,
    parent_sequence TEXT NOT NULL,
    modified_display TEXT,
    operation_json TEXT NOT NULL,
    modification_type TEXT NOT NULL,
    direction TEXT NOT NULL,
    source_collection TEXT NOT NULL,
    source_reference_id TEXT NOT NULL,
    normalization_status TEXT NOT NULL,
    mapping_version TEXT NOT NULL,
    was_reoriented INTEGER NOT NULL,
    limitations_json TEXT NOT NULL,
    exclusion_reasons_json TEXT NOT NULL
);
CREATE TABLE evidence_records (
    evidence_record_id TEXT PRIMARY KEY,
    source_collection TEXT NOT NULL,
    source_record_id TEXT NOT NULL,
    chemical_pair_id TEXT,
    evaluation_role TEXT NOT NULL,
    pair_quality TEXT,
    pair_score REAL,
    target_family TEXT NOT NULL,
    target_species TEXT,
    strain TEXT,
    endpoint TEXT NOT NULL,
    parent_value REAL,
    modified_value REAL,
    delta_value REAL,
    effect_label TEXT,
    assay_comparability TEXT NOT NULL,
    context_availability_json TEXT NOT NULL,
    source_reference_id TEXT NOT NULL,
    parent_sequence TEXT,
    modification_type TEXT,
    operation_json TEXT,
    runtime_eligible INTEGER NOT NULL,
    exclusion_reasons_json TEXT NOT NULL,
    FOREIGN KEY (chemical_pair_id) REFERENCES chemical_pairs(chemical_pair_id)
);
CREATE TABLE pair_effects (
    effect_id TEXT PRIMARY KEY,
    chemical_pair_id TEXT NOT NULL,
    modification_type TEXT NOT NULL,
    target_family TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    evidence_scope_id TEXT NOT NULL,
    observation_count INTEGER NOT NULL,
    median_delta_log2_mic REAL NOT NULL,
    min_delta_log2_mic REAL NOT NULL,
    max_delta_log2_mic REAL NOT NULL,
    dominant_effect_label TEXT NOT NULL,
    direction_consistency REAL NOT NULL,
    confidence_level TEXT NOT NULL,
    source_reference_id TEXT NOT NULL,
    runtime_eligible INTEGER NOT NULL,
    FOREIGN KEY (chemical_pair_id) REFERENCES chemical_pairs(chemical_pair_id)
);
CREATE TABLE evidence_cards (
    evidence_id TEXT PRIMARY KEY,
    chemical_pair_id TEXT NOT NULL,
    modification_type TEXT NOT NULL,
    target_family TEXT NOT NULL,
    dominant_effect_label TEXT NOT NULL,
    source_reference_id TEXT NOT NULL,
    runtime_eligible INTEGER NOT NULL,
    card_json TEXT NOT NULL,
    FOREIGN KEY (chemical_pair_id) REFERENCES chemical_pairs(chemical_pair_id)
);
CREATE TABLE supplement_pairs (
    global_pair_id TEXT PRIMARY KEY,
    split TEXT NOT NULL,
    mapping_status TEXT NOT NULL,
    chemical_pair_id TEXT,
    was_reoriented INTEGER NOT NULL,
    limitations_json TEXT NOT NULL,
    exclusion_reasons_json TEXT NOT NULL,
    raw_json TEXT NOT NULL
);
CREATE TABLE supplement_metrics (
    metric_id TEXT PRIMARY KEY,
    global_pair_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    evaluation_role TEXT NOT NULL,
    chemical_pair_id TEXT,
    raw_json TEXT NOT NULL
);
CREATE TABLE leakage_exclusions (
    evidence_record_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    matched_sequence TEXT,
    identity REAL,
    coverage REAL,
    PRIMARY KEY (evidence_record_id, reason, matched_sequence)
);
CREATE INDEX idx_evidence_runtime ON evidence_records
    (modification_type, target_family, pair_quality, evaluation_role, runtime_eligible);
CREATE INDEX idx_evidence_pair ON evidence_records (chemical_pair_id);
CREATE INDEX idx_evidence_source ON evidence_records (source_collection, source_reference_id);
CREATE INDEX idx_pair_effect_type ON pair_effects
    (modification_type, target_family, dominant_effect_label, runtime_eligible);
CREATE INDEX idx_card_type ON evidence_cards
    (modification_type, target_family, dominant_effect_label, runtime_eligible);
CREATE INDEX idx_pair_parent ON chemical_pairs (parent_sequence);
"""


@dataclass(frozen=True)
class BuildResult:
    database_path: Path
    manifest_path: Path
    coverage_report_path: Path
    leakage_report_path: Path
    build_report_path: Path
    manifest: dict[str, Any]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_id(prefix: str, *values: str, length: int) -> str:
    digest = hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:length]}"


def _float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _effect(delta: float) -> str:
    if delta <= -1.0:
        return "IMPROVE"
    if delta >= 1.0:
        return "WORSEN"
    return "NEUTRAL"


def _flip_effect(label: str) -> str:
    return {"IMPROVE": "WORSEN", "WORSEN": "IMPROVE"}.get(label, label)


def _role(source: str, split: str, row: dict[str, Any]) -> str:
    if source == "dbaasp":
        return {
            "train": "training_retrieval",
            "validation": "validation_holdout",
            "test": "test_holdout",
        }[split]
    return str(row.get("use_tier") or (
        "strict_external" if row.get("in_strict_no_main_overlap") in {True, "1", 1} else "seen_scaffold_external"
    ))


def _source_metadata(paths: Iterable[Path], *, strict_snapshot: bool) -> list[dict[str, Any]]:
    metadata: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = _sha256_file(path)
        expected = EXPECTED_SNAPSHOTS.get(path.name)
        if strict_snapshot and expected != digest:
            raise ValueError(
                f"source snapshot mismatch for {path.name}: expected {expected}, got {digest}"
            )
        metadata.append(
            {
                "path": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": digest,
                "split": SPLIT_BY_NAME.get(path.name),
            }
        )
    return metadata


def _pair_identity(
    row: dict[str, Any], mapping: MappingResult, *, source: str
) -> tuple[str, str, str]:
    assert mapping.operation is not None and mapping.parent_sequence is not None
    if source == "dbaasp":
        parent_identity = canonical_json(
            {
                "sequence": mapping.parent_sequence,
                "signature": json.loads(canonical_signature(row.get("parent_modification_signature"))),
            }
        )
        modified_identity = canonical_json(
            {
                "display": str(row.get("modified_display_sequence") or "").upper(),
                "signature": json.loads(canonical_signature(row.get("modified_modification_signature"))),
            }
        )
    else:
        parent_is_modified = mapping.was_reoriented
        parent_identity = canonical_json(
            {
                "sequence": mapping.parent_sequence,
                "c_amide": row.get("modified_c_amide") if parent_is_modified else row.get("parent_c_amide"),
                "n_acetyl": row.get("modified_n_acetyl") if parent_is_modified else row.get("parent_n_acetyl"),
                "smiles": row.get("modified_smiles") if parent_is_modified else row.get("parent_smiles"),
            }
        )
        modified_identity = canonical_json(
            {
                "sequence": canonical_sequence(
                    row.get("parent_sequence_normalized") if parent_is_modified else row.get("modified_sequence_normalized")
                ),
                "c_amide": row.get("parent_c_amide") if parent_is_modified else row.get("modified_c_amide"),
                "n_acetyl": row.get("parent_n_acetyl") if parent_is_modified else row.get("modified_n_acetyl"),
                "smiles": row.get("parent_smiles") if parent_is_modified else row.get("modified_smiles"),
            }
        )
    pair_id = _stable_id(
        "PAIR", parent_identity, canonical_json(mapping.operation), modified_identity, length=32
    )
    return pair_id, parent_identity, modified_identity


def _insert_pair(
    connection: sqlite3.Connection,
    row: dict[str, Any],
    mapping: MappingResult,
    *,
    source: str,
    source_reference_id: str,
) -> str:
    pair_id, _, _ = _pair_identity(row, mapping, source=source)
    modified_display = (
        row.get("modified_display_sequence")
        if source == "dbaasp"
        else row.get("parent_sequence_raw") if mapping.was_reoriented else row.get("modified_sequence_raw")
    )
    connection.execute(
        """
        INSERT OR IGNORE INTO chemical_pairs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            pair_id,
            str(row.get("parent_peptide_id") or row.get("global_pair_id") or ""),
            str(row.get("modified_peptide_id") or row.get("global_pair_id") or ""),
            mapping.parent_sequence,
            modified_display,
            canonical_json(mapping.operation),
            mapping.operation["type"],
            "parent_to_modified",
            source,
            source_reference_id,
            "normalized",
            SUPPLEMENT_MAPPING_VERSION if source == "supplement_literature" else BUILDER_VERSION,
            int(mapping.was_reoriented),
            canonical_json(list(mapping.limitations)),
            canonical_json(list(mapping.exclusion_reasons)),
        ),
    )
    return pair_id


def _load_sources(paths: list[Path]) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[tuple[str, str], str]
]:
    pair_rows: list[dict[str, Any]] = []
    supplement_pairs: list[dict[str, Any]] = []
    supplement_metrics: list[dict[str, Any]] = []
    family_keys: dict[tuple[str, str], str] = {}
    for path in paths:
        split = SPLIT_BY_NAME[path.name]
        for row in iter_sheet_rows(path, "pair_auxiliary"):
            row["_file_split"] = split
            pair_rows.append(row)
        for row in iter_sheet_rows(path, "split_entities"):
            if row.get("source_collection_label") == "dbaasp" and row.get("peptide_id"):
                family_keys[(split, str(row["peptide_id"]))] = str(row.get("parent_family_key") or "")
        for row in iter_sheet_rows(path, "supplement_source_pairs"):
            row["_file_split"] = split
            supplement_pairs.append(row)
        for row in iter_sheet_rows(path, "supplement_source_metrics"):
            row["_file_split"] = split
            supplement_metrics.append(row)
    return pair_rows, supplement_pairs, supplement_metrics, family_keys


def _insert_dbaasp_evidence(
    connection: sqlite3.Connection,
    rows: list[dict[str, Any]],
    mappings: dict[str, MappingResult],
    leakage_matches: dict[str, list[dict[str, Any]]],
    family_keys: dict[tuple[str, str], str],
    heldout_family_keys: set[str],
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        if row.get("source_collection_label") != "dbaasp":
            continue
        split = str(row.get("split") or row["_file_split"])
        source_record_id = str(row["pair_id"])
        mapping = mappings[source_record_id]
        reasons = list(mapping.exclusion_reasons)
        pair_id: str | None = None
        source_reference = f"DBAASP:{row.get('parent_peptide_id')}:{row.get('modified_peptide_id')}"
        if mapping.operation is not None and mapping.parent_sequence is not None:
            pair_id = _insert_pair(
                connection, row, mapping, source="dbaasp", source_reference_id=source_reference
            )
        runtime_eligible = (
            split == "train"
            and pair_id is not None
            and row.get("pair_quality") == "A"
            and str(row.get("same_publication")) in {"1", "True", "true"}
            and not row.get("context_conflicts")
        )
        if runtime_eligible and mapping.parent_sequence in leakage_matches:
            runtime_eligible = False
            for match in leakage_matches[mapping.parent_sequence]:
                reasons.append(match["kind"])
        family_key = family_keys.get((split, str(row.get("parent_peptide_id"))), "")
        if runtime_eligible and family_key and family_key in heldout_family_keys:
            runtime_eligible = False
            reasons.append("PARENT_SCAFFOLD_EMBARGO")
        source_mic = _float(row.get("source_mic_uM"))
        target_mic = _float(row.get("target_mic_uM"))
        delta = _float(row.get("delta_log2_MIC"))
        if source_mic is None or target_mic is None or delta is None or source_mic <= 0 or target_mic <= 0:
            runtime_eligible = False
            reasons.append("INVALID_MIC")
        elif abs(delta - math.log2(target_mic / source_mic)) > 1e-8:
            runtime_eligible = False
            reasons.append("DELTA_MISMATCH")
        label = _effect(delta) if delta is not None else None
        if label != str(row.get("effect_label") or "").upper():
            runtime_eligible = False
            reasons.append("EFFECT_LABEL_MISMATCH")
        evidence_id = _stable_id("REC", "dbaasp", source_record_id, length=24)
        operation_json = canonical_json(mapping.operation) if mapping.operation else None
        connection.execute(
            """
            INSERT INTO evidence_records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evidence_id, "dbaasp", source_record_id, pair_id, _role("dbaasp", split, row),
                row.get("pair_quality"), _float(row.get("pair_score")),
                str(row.get("target_family_head") or "UNAVAILABLE"), None, None, "MIC",
                source_mic, target_mic, delta, label, "EXACT",
                canonical_json({
                    "target_family": True,
                    "target_species": False,
                    "strain": False,
                    "medium": False,
                    "cfu": False,
                    "ph": False,
                    "salt": False,
                    "source_reference": False,
                }),
                source_reference, mapping.parent_sequence,
                mapping.operation["type"] if mapping.operation else None,
                operation_json, int(runtime_eligible), canonical_json(sorted(set(reasons))),
            ),
        )
        if not runtime_eligible:
            counts["excluded"] += 1
        else:
            counts["runtime_eligible"] += 1
        counts[f"mapping_{mapping.status.lower()}"] += 1
        for match in leakage_matches.get(mapping.parent_sequence or "", []):
            connection.execute(
                "INSERT OR IGNORE INTO leakage_exclusions VALUES (?, ?, ?, ?, ?)",
                (evidence_id, match["kind"], match["heldout_sequence"], match["identity"], match["coverage"]),
            )
    return counts


def _insert_supplement_facts(
    connection: sqlite3.Connection,
    pair_rows: list[dict[str, Any]],
    metric_rows: list[dict[str, Any]],
    mappings: dict[str, MappingResult],
) -> Counter[str]:
    counts: Counter[str] = Counter()
    pairs_by_id = {str(row["global_pair_id"]): row for row in pair_rows}
    chemical_ids: dict[str, str] = {}
    for global_pair_id, row in pairs_by_id.items():
        mapping = mappings[global_pair_id]
        source_reference = str(row.get("source_doi") or row.get("study_id") or global_pair_id)
        chemical_pair_id = None
        if mapping.operation is not None and mapping.parent_sequence is not None:
            chemical_pair_id = _insert_pair(
                connection,
                row,
                mapping,
                source="supplement_literature",
                source_reference_id=source_reference,
            )
            chemical_ids[global_pair_id] = chemical_pair_id
        connection.execute(
            "INSERT INTO supplement_pairs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                global_pair_id, str(row.get("split") or row["_file_split"]), mapping.status,
                chemical_pair_id, int(mapping.was_reoriented), canonical_json(list(mapping.limitations)),
                canonical_json(list(mapping.exclusion_reasons)), canonical_json(row),
            ),
        )
        counts[f"mapping_{mapping.status.lower()}"] += 1
    for row in metric_rows:
        metric_id = str(row["metric_id"])
        global_pair_id = str(row["global_pair_id"])
        pair_row = pairs_by_id[global_pair_id]
        mapping = mappings[global_pair_id]
        chemical_pair_id = chemical_ids.get(global_pair_id)
        endpoint = str(row.get("assay_type") or "UNAVAILABLE").upper()
        evaluation_role = _role(
            "supplement_literature", str(row.get("split") or row["_file_split"]), row
        )
        source_reference = str(row.get("source_doi") or row.get("study_id") or global_pair_id)
        parent_value = _float(row.get("parent_uM")) or _float(row.get("parent_numeric"))
        modified_value = _float(row.get("modified_uM")) or _float(row.get("modified_numeric"))
        delta = _float(row.get("delta_log2_recomputed"))
        label = str(row.get("effect_label_recomputed") or "").upper() or None
        if mapping.was_reoriented:
            parent_value, modified_value = modified_value, parent_value
            delta = -delta if delta is not None else None
            label = _flip_effect(label) if label else None
        comparison = str(row.get("pair_value_status") or "").lower()
        assay = "EXACT" if comparison == "exact" else "NEAR" if comparison else "WEAK"
        evidence_id = _stable_id("REC", "supplement_literature", metric_id, length=24)
        connection.execute(
            "INSERT INTO supplement_metrics VALUES (?, ?, ?, ?, ?, ?)",
            (metric_id, global_pair_id, endpoint, evaluation_role, chemical_pair_id, canonical_json(row)),
        )
        connection.execute(
            """
            INSERT INTO evidence_records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evidence_id, "supplement_literature", metric_id, chemical_pair_id, evaluation_role,
                pair_row.get("quality"), None, str(row.get("target_family_head") or "UNAVAILABLE"),
                row.get("target"), row.get("strain_or_matrix"), endpoint, parent_value, modified_value,
                delta, label, assay,
                canonical_json({
                    "target_family": bool(row.get("target_family_head")),
                    "target_species": bool(row.get("target")),
                    "strain": bool(row.get("strain_or_matrix")),
                    "medium": bool(row.get("experimental_context")),
                    "cfu": False, "ph": False, "salt": False,
                    "source_reference": bool(row.get("source_doi") or row.get("study_id")),
                }),
                source_reference, mapping.parent_sequence,
                mapping.operation["type"] if mapping.operation else None,
                canonical_json(mapping.operation) if mapping.operation else None,
                0, canonical_json(["V1_SOURCE_POLICY_EXCLUDES_SUPPLEMENT"]),
            ),
        )
        counts[f"endpoint_{endpoint.lower()}"] += 1
        counts["metrics"] += 1
    return counts


def _aggregate_runtime(connection: sqlite3.Connection, knowledge_version: str) -> tuple[int, int]:
    rows = connection.execute(
        """
        SELECT * FROM evidence_records
        WHERE runtime_eligible = 1 AND endpoint = 'MIC' AND chemical_pair_id IS NOT NULL
        ORDER BY evidence_record_id
        """
    ).fetchall()
    grouped: dict[tuple[str, str, str, str], list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        scope = f"{row['source_collection']}:{row['evaluation_role']}"
        grouped[(row["chemical_pair_id"], row["target_family"], row["endpoint"], scope)].append(row)
    validator = LocalSchemaValidator()
    for key, observations in sorted(grouped.items()):
        chemical_pair_id, target_family, endpoint, scope = key
        deltas = sorted(float(row["delta_value"]) for row in observations)
        labels = Counter(str(row["effect_label"]) for row in observations)
        median = statistics.median(deltas)
        median_label = _effect(median)
        dominant = sorted(labels, key=lambda label: (-labels[label], label != median_label, label))[0]
        consistency = labels[dominant] / len(observations)
        confidence = "HIGH" if consistency >= 0.8 else "MEDIUM" if consistency >= 0.6 else "LOW"
        pair = connection.execute(
            "SELECT * FROM chemical_pairs WHERE chemical_pair_id = ?", (chemical_pair_id,)
        ).fetchone()
        effect_id = _stable_id("EFFECT", chemical_pair_id, target_family, endpoint, scope, length=24)
        source_reference = sorted(str(row["source_reference_id"]) for row in observations)[0]
        connection.execute(
            "INSERT INTO pair_effects VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                effect_id, chemical_pair_id, pair["modification_type"], target_family, endpoint, scope,
                len(observations), median, min(deltas), max(deltas), dominant, consistency,
                confidence, source_reference, 1,
            ),
        )
        evidence_id = _stable_id("EV", effect_id, length=24)
        card = {
            "evidence_id": evidence_id,
            "chemical_pair_id": chemical_pair_id,
            "parent_sequence": pair["parent_sequence"],
            "operation": json.loads(pair["operation_json"]),
            "modification_type": pair["modification_type"],
            "target_family": target_family,
            "effect": {
                "label": dominant,
                "median_delta_log2_mic": round(median, 6),
                "minimum_delta_log2_mic": round(min(deltas), 6),
                "maximum_delta_log2_mic": round(max(deltas), 6),
                "observation_count": len(observations),
                "direction_consistency": round(consistency, 6),
            },
            "evidence_quality": {
                "pair_quality": "A",
                "confidence": confidence,
                "assay_comparability": "EXACT",
            },
            "provenance": {
                "source_collection": "dbaasp",
                "source_reference_id": source_reference,
                "evaluation_role": "training_retrieval",
                "knowledge_version": knowledge_version,
            },
            "limitations": [
                "FAMILY_LEVEL_TARGET_ONLY",
                "SPECIES_STRAIN_AND_ASSAY_CONTEXT_UNAVAILABLE",
                "MATCHED_PAIR_IS_CONTEXTUAL_NOT_CAUSAL",
            ],
        }
        validator.assert_valid(card, CARD_SCHEMA)
        connection.execute(
            "INSERT INTO evidence_cards VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                evidence_id, chemical_pair_id, pair["modification_type"], target_family, dominant,
                source_reference, 1, canonical_json(card),
            ),
        )
    return len(rows), len(grouped)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_knowledge_base(
    source_paths: list[Path],
    output_dir: Path,
    *,
    knowledge_version: str = "1.0.0",
    strict_snapshot: bool = True,
) -> BuildResult:
    if {path.name for path in source_paths} != set(SPLIT_BY_NAME):
        raise ValueError("source_paths must contain exactly the train, validation, and test V6 workbooks")
    source_paths = sorted((path.resolve() for path in source_paths), key=lambda path: path.name)
    source_metadata = _source_metadata(source_paths, strict_snapshot=strict_snapshot)
    pair_rows, supplement_pairs, supplement_metrics, family_keys = _load_sources(source_paths)
    validator = GenerationRuleValidator()
    dbaasp_rows = [row for row in pair_rows if row.get("source_collection_label") == "dbaasp"]
    dbaasp_mappings = {
        str(row["pair_id"]): map_dbaasp_row(row, validator) for row in dbaasp_rows
    }
    supplement_mappings = {
        str(row["global_pair_id"]): map_supplement_row(row, validator) for row in supplement_pairs
    }
    training_sequences = {
        mapping.parent_sequence
        for row in dbaasp_rows
        if str(row.get("split") or row["_file_split"]) == "train"
        for mapping in [dbaasp_mappings[str(row["pair_id"])]]
        if mapping.operation is not None and mapping.parent_sequence is not None
    }
    heldout_sequences = {
        sequence
        for row in pair_rows
        if str(row.get("split") or row["_file_split"]) in {"validation", "test"}
        for sequence in [canonical_sequence(row.get("parent_display_sequence"))]
        if sequence is not None
    }
    heldout_sequences.update(
        sequence
        for row in supplement_pairs
        for sequence in [canonical_sequence(row.get("parent_sequence_normalized"))]
        if sequence is not None and str(row.get("split") or row["_file_split"]) == "test"
    )
    leakage_matches, sensitivity, cluster_stats = clustered_leakage_matches(
        training_sequences, heldout_sequences
    )
    heldout_family_keys = {
        key for (split, _), key in family_keys.items() if split in {"validation", "test"} and key
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = output_dir / "amp_matched_pairs.sqlite"
    manifest_path = output_dir / "knowledge_manifest.json"
    coverage_path = output_dir / "coverage_report.json"
    leakage_path = output_dir / "leakage_report.json"
    build_report_path = output_dir / "build_report.md"
    descriptor, temporary_name = tempfile.mkstemp(prefix=".knowledge-", suffix=".sqlite", dir=output_dir)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        connection = sqlite3.connect(temporary_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA_SQL)
        for row in pair_rows:
            source = str(row.get("source_collection_label") or "unknown")
            connection.execute(
                "INSERT INTO source_records VALUES (?, ?, ?, ?, ?)",
                (
                    "pair_auxiliary", source, str(row["pair_id"]),
                    str(row.get("split") or row["_file_split"]), canonical_json(row),
                ),
            )
        dbaasp_counts = _insert_dbaasp_evidence(
            connection, dbaasp_rows, dbaasp_mappings, leakage_matches,
            family_keys, heldout_family_keys,
        )
        supplement_counts = _insert_supplement_facts(
            connection, supplement_pairs, supplement_metrics, supplement_mappings
        )
        runtime_observations, runtime_effects = _aggregate_runtime(connection, knowledge_version)
        table_counts = {
            table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in (
                "source_records", "chemical_pairs", "evidence_records", "pair_effects",
                "evidence_cards", "supplement_pairs", "supplement_metrics", "leakage_exclusions",
            )
        }
        source_snapshot_id = hashlib.sha256(
            canonical_json(source_metadata).encode("ascii")
        ).hexdigest()
        coverage = {
            "pair_auxiliary": {
                "total": len(pair_rows),
                "by_source": dict(sorted(Counter(str(row.get("source_collection_label")) for row in pair_rows).items())),
                "by_split": dict(sorted(Counter(str(row.get("split") or row["_file_split"]) for row in pair_rows).items())),
            },
            "dbaasp": dict(sorted(dbaasp_counts.items())),
            "supplement": dict(sorted(supplement_counts.items())),
            "supplement_pair_mapping": dict(sorted(Counter(mapping.status for mapping in supplement_mappings.values()).items())),
            "runtime": {
                "eligible_observation_count": runtime_observations,
                "pair_effect_count": runtime_effects,
                "evidence_card_count": table_counts["evidence_cards"],
            },
            "tables": table_counts,
        }
        leakage = {
            "rule": {
                "alignment": "BLOSUM62 global; gap_open=-10; gap_extend=-0.5",
                "identity_threshold": 0.8,
                "paired_coverage_threshold": 0.8,
            },
            "training_sequence_count": len(training_sequences),
            "heldout_sequence_count": len(heldout_sequences),
            "embargoed_training_sequence_count": len(leakage_matches),
            "match_count": sum(len(items) for items in leakage_matches.values()),
            "cluster_statistics": cluster_stats,
            "sensitivity_pair_counts": sensitivity,
            "source_reference_availability": {
                "dbaasp": "SOURCE_REFERENCE_UNAVAILABLE",
                "supplement_literature": "AVAILABLE_BUT_NOT_RUNTIME_IN_V1",
            },
            "matches": [
                {"training_sequence": sequence, **match}
                for sequence, matches in sorted(leakage_matches.items())
                for match in matches
            ],
        }
        manifest = {
            "knowledge_version": knowledge_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_snapshot_id": source_snapshot_id,
            "source_files": source_metadata,
            "builder_version": BUILDER_VERSION,
            "operation_schema_version": "1.2",
            "rule_version": validator.registry["rule_version"],
            "supplement_mapping_version": SUPPLEMENT_MAPPING_VERSION,
            "effect_definition_version": EFFECT_DEFINITION_VERSION,
            "retrieval_feature_version": RETRIEVAL_FEATURE_VERSION,
            "counts": coverage,
        }
        manifest_hash = hashlib.sha256(canonical_json(manifest).encode("ascii")).hexdigest()
        connection.executemany(
            "INSERT INTO knowledge_metadata VALUES (?, ?)",
            [("knowledge_version", knowledge_version), ("manifest_hash", manifest_hash)],
        )
        connection.commit()
        connection.execute("PRAGMA optimize")
        connection.close()
        _write_json(manifest_path, manifest)
        _write_json(coverage_path, coverage)
        _write_json(leakage_path, leakage)
        build_report_path.write_text(
            "# Matched-Pair Knowledge Build Report\n\n"
            f"- Knowledge version: `{knowledge_version}`\n"
            f"- Source snapshot: `{source_snapshot_id}`\n"
            f"- Runtime observations: {runtime_observations}\n"
            f"- Pair effects/evidence cards: {runtime_effects}\n"
            f"- Embargoed training sequences: {len(leakage_matches)}\n"
            f"- Supplement runtime policy: excluded from V1 retrieval\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, database_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return BuildResult(
        database_path, manifest_path, coverage_path, leakage_path, build_report_path, manifest
    )
