"""Adapt generation operations to the frozen filter's event feature contract."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


SELECTED_NAMES = {
    "C_TERMINAL_AMIDATION": "c_terminal_amidation",
    "N_TERMINAL_ACETYLATION": "n_terminal_acetylation",
    "D_AMINO_ACID": "d_amino_acid",
    "LIPIDATION": "lipidation",
    "PEGYLATION": "pegylation",
    "GLYCOSYLATION": "glycosylation",
    "DISULFIDE_BOND": "disulfide_bond",
    "HEAD_TO_TAIL_CYCLIZATION": "head_to_tail_cyclization",
    "LACTAM_BRIDGE": "lactam_bridge",
    "N_METHYLATION": "n_methylation",
    "ORNITHINE": "ornithine",
    "D_ORNITHINE": "d_ornithine",
    "DIAMINOBUTYRIC_ACID": "diaminobutyric_acid",
    "D_DIAMINOBUTYRIC_ACID": "d_diaminobutyric_acid",
    "DIAMINOPROPIONIC_ACID": "diaminopropionic_acid",
    "NORLEUCINE": "norleucine",
    "X_RESIDUE_PLACEHOLDER": "x_residue_placeholder",
}

MACRO_COLUMNS = {
    "TERMINAL_MODIFICATION": "terminal_modification",
    "CHIRALITY_AND_RESIDUE": "chirality_and_residue",
    "PENDANT_GROUP": "pendant_group",
    "TOPOLOGY": "topology",
    "BACKBONE_AND_SCAFFOLD": "backbone_and_scaffold",
    "UNKNOWN_OR_UNRESOLVED": "unknown_or_unresolved",
}


@dataclass(frozen=True)
class Event:
    name: str
    macro: str
    position: int | tuple[int, ...] | str | None
    before: str = ""
    after: str = ""
    changes: tuple[str, ...] = ()
    confidence: str = "high"
    requires_manual_review: bool = False
    chain: str = ""


def empty_event_features() -> dict[str, Any]:
    row: dict[str, Any] = {
        "event_total_count": 0,
        "event_reliable_count": 0,
        "event_low_confidence_count": 0,
        "event_manual_review_count": 0,
        "event_terminal_count": 0,
        "event_n_terminal_count": 0,
        "event_c_terminal_count": 0,
        "event_internal_count": 0,
        "event_unpositioned_count": 0,
        "event_positioned_count": 0,
        "event_n_terminal_region_count": 0,
        "event_middle_region_count": 0,
        "event_c_terminal_region_count": 0,
        "event_multichain_count": 0,
        "mean_position_fraction": math.nan,
        "min_position_fraction": math.nan,
        "max_position_fraction": math.nan,
        "topology_span_mean": math.nan,
        "topology_span_max": math.nan,
        "changes_backbone_event_count": 0,
        "changes_charge_event_count": 0,
        "changes_mass_event_count": 0,
        "changes_stereochemistry_event_count": 0,
        "changes_topology_event_count": 0,
        "event_scope": "unmodified",
        "event_position_scope": "none",
        "dominant_macro_category": "unmodified",
    }
    for macro in MACRO_COLUMNS.values():
        row[f"{macro}_event_count"] = 0
        row[f"has_{macro}"] = 0
    for name in SELECTED_NAMES.values():
        row[f"{name}_event_count"] = 0
        row[f"has_{name}"] = 0
    return row


def _operation_events(
    parent_sequence: str, operation: Mapping[str, Any]
) -> list[Event]:
    kind = str(operation["type"])
    if kind == "C_TERMINAL_AMIDATION":
        return [Event(kind, "TERMINAL_MODIFICATION", "C-terminus", changes=("charge", "mass"))]
    if kind == "N_TERMINAL_ACETYLATION":
        return [Event(kind, "TERMINAL_MODIFICATION", "N-terminus", changes=("charge", "mass"))]
    if kind == "D_AMINO_ACID_SUBSTITUTION":
        return [
            Event(
                "D_AMINO_ACID",
                "CHIRALITY_AND_RESIDUE",
                int(position),
                before=parent_sequence[int(position) - 1],
                after=f"D-{parent_sequence[int(position) - 1]}",
                changes=("stereochemistry",),
            )
            for position in operation["positions"]
        ]
    if kind == "LIPIDATION":
        site = operation["attachment_site"]
        position: str | int = (
            "N-terminus" if site["kind"] == "N_TERMINUS" else int(site["position"])
        )
        return [
            Event(
                kind,
                "PENDANT_GROUP",
                position,
                after=str(operation["lipid_id"]),
                changes=("charge", "mass"),
            )
        ]
    if kind == "DISULFIDE_BOND":
        left, right = sorted(int(value) for value in operation["cysteine_positions"])
        return [Event(kind, "TOPOLOGY", (left, right), changes=("mass", "topology"))]
    if kind == "HEAD_TO_TAIL_CYCLIZATION":
        return [Event(kind, "TOPOLOGY", (1, len(parent_sequence)), changes=("topology",))]
    if kind == "LACTAM_BRIDGE":
        left, right = sorted(
            (int(operation["amine_position"]), int(operation["carboxyl_position"]))
        )
        return [Event(kind, "TOPOLOGY", (left, right), changes=("charge", "mass", "topology"))]
    if kind == "N_METHYLATION":
        position = int(operation["position"])
        return [
            Event(
                kind,
                "BACKBONE_AND_SCAFFOLD",
                position,
                before=parent_sequence[position - 1],
                after=f"NMe-{parent_sequence[position - 1]}",
                changes=("backbone", "mass"),
            )
        ]
    if kind in {
        "ORNITHINE",
        "D_ORNITHINE",
        "DIAMINOBUTYRIC_ACID",
        "D_DIAMINOBUTYRIC_ACID",
        "DIAMINOPROPIONIC_ACID",
        "NORLEUCINE",
    }:
        position = int(operation["position"])
        changes = ("mass", "stereochemistry") if kind.startswith("D_") else ("mass",)
        return [
            Event(
                kind,
                "CHIRALITY_AND_RESIDUE",
                position,
                before=parent_sequence[position - 1],
                after=kind,
                changes=changes,
            )
        ]
    if kind == "HYDROCARBON_STAPLE":
        left, right = sorted(int(value) for value in operation["positions"])
        return [
            Event(
                kind,
                "TOPOLOGY",
                (left, right),
                after=str(operation["staple_id"]),
                changes=("backbone", "mass", "topology"),
            )
        ]
    if kind == "NONCANONICAL_RESIDUE_SUBSTITUTION":
        position = int(operation["position"])
        return [
            Event(
                "X_RESIDUE_PLACEHOLDER",
                "CHIRALITY_AND_RESIDUE",
                position,
                before=parent_sequence[position - 1],
                after=str(operation["residue_id"]),
                changes=("backbone", "mass"),
            )
        ]
    if kind == "PEGYLATION":
        return [
            Event(
                kind,
                "PENDANT_GROUP",
                "N-terminus",
                after=str(operation["peg_id"]),
                changes=("charge", "mass"),
            )
        ]
    if kind == "GLYCOSYLATION":
        return [
            Event(
                kind,
                "PENDANT_GROUP",
                "N-terminus",
                after=str(operation["glycan_id"]),
                changes=("mass",),
            )
        ]
    if kind == "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION":
        return [
            Event(
                kind,
                "TOPOLOGY",
                (1, len(parent_sequence)),
                after=str(operation["template_id"]),
                changes=("backbone", "mass", "topology"),
            )
        ]
    if kind == "BRANCHED_LIPIDATION":
        return [
            Event(
                "LIPIDATION",
                "PENDANT_GROUP",
                "N-terminus",
                after=f"{operation['scaffold_id']}:{operation['lipid_id']}:2",
                changes=("charge", "mass"),
            )
        ]
    raise ValueError(f"Unsupported modification type for filtering: {kind}")


def build_event_features(
    parent_sequence: str, operations: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    events = [
        event
        for operation in operations
        for event in _operation_events(parent_sequence, operation)
    ]
    return build_event_features_from_events(parent_sequence, events)


def build_event_features_from_events(
    parent_sequence: str, events: Sequence[Event]
) -> dict[str, Any]:
    """Summarize arbitrary normalized events with Jiayifilter's fixed contract.

    The frozen models do not receive a free-text modification name.  Unknown
    chemistry is represented by the structure embedding plus these stable
    macro, position, and change features.
    """
    row = empty_event_features()
    if not events:
        return row

    length = max(len(parent_sequence), 1)
    fractions: list[float] = []
    spans: list[float] = []
    macros: dict[str, int] = {}
    row["event_total_count"] = len(events)
    row["event_reliable_count"] = sum(
        event.confidence.casefold() != "low" for event in events
    )
    row["event_low_confidence_count"] = sum(
        event.confidence.casefold() == "low" for event in events
    )
    row["event_manual_review_count"] = sum(
        event.requires_manual_review for event in events
    )

    for event in events:
        macro_col = MACRO_COLUMNS.get(event.macro)
        if macro_col:
            row[f"{macro_col}_event_count"] += 1
            row[f"has_{macro_col}"] = 1
            macros[event.macro] = macros.get(event.macro, 0) + 1
        selected = SELECTED_NAMES.get(event.name)
        if selected:
            row[f"{selected}_event_count"] += 1
            row[f"has_{selected}"] = 1
        for change in event.changes:
            row[f"changes_{change}_event_count"] += 1

        if event.position == "N-terminus":
            row["event_terminal_count"] += 1
            row["event_n_terminal_count"] += 1
        elif event.position == "C-terminus":
            row["event_terminal_count"] += 1
            row["event_c_terminal_count"] += 1
        elif isinstance(event.position, int):
            row["event_internal_count"] += 1
            row["event_positioned_count"] += 1
            fraction = min(max(event.position / length, 0.0), 1.0)
            fractions.append(fraction)
            if fraction <= 0.2:
                row["event_n_terminal_region_count"] += 1
            elif fraction >= 0.8:
                row["event_c_terminal_region_count"] += 1
            else:
                row["event_middle_region_count"] += 1
        elif isinstance(event.position, tuple):
            positions = event.position
            row["event_internal_count"] += 1
            row["event_positioned_count"] += 1
            fractions.extend(
                min(max(position / length, 0.0), 1.0) for position in positions
            )
            for position in positions:
                fraction = min(max(position / length, 0.0), 1.0)
                if fraction <= 0.2:
                    row["event_n_terminal_region_count"] += 1
                elif fraction >= 0.8:
                    row["event_c_terminal_region_count"] += 1
                else:
                    row["event_middle_region_count"] += 1
            if event.macro == "TOPOLOGY" and len(positions) >= 2:
                spans.append(max(max(positions) - min(positions), 0) / length)
        else:
            row["event_unpositioned_count"] += 1

        if "|" in event.chain or ";" in event.chain or event.chain.startswith("monomer:"):
            row["event_multichain_count"] += 1

    if fractions:
        row["mean_position_fraction"] = float(np.mean(fractions))
        row["min_position_fraction"] = float(np.min(fractions))
        row["max_position_fraction"] = float(np.max(fractions))
    if spans:
        row["topology_span_mean"] = float(np.mean(spans))
        row["topology_span_max"] = float(np.max(spans))

    if len(macros) == 1:
        row["dominant_macro_category"] = next(iter(macros))
    elif len(macros) > 1:
        row["dominant_macro_category"] = "mixed"
    has_terminal = row["event_terminal_count"] > 0
    has_internal = row["event_internal_count"] > 0
    has_topology = row["topology_event_count"] > 0
    has_unknown = row["unknown_or_unresolved_event_count"] > 0
    if has_unknown and row["event_total_count"] == row["unknown_or_unresolved_event_count"]:
        row["event_scope"] = "unresolved_only"
    elif sum((has_terminal, has_internal, has_topology)) > 1:
        row["event_scope"] = "mixed"
    elif has_terminal:
        row["event_scope"] = "terminal_only"
    elif has_internal:
        row["event_scope"] = "internal_only"
    elif has_topology:
        row["event_scope"] = "topology_only"
    else:
        row["event_scope"] = "other"

    if row["event_positioned_count"] and row["event_unpositioned_count"]:
        row["event_position_scope"] = "mixed_position_known_unknown"
    elif row["event_positioned_count"]:
        row["event_position_scope"] = "positioned"
    elif row["event_terminal_count"]:
        row["event_position_scope"] = "terminal"
    else:
        row["event_position_scope"] = "unpositioned"
    return row


def event_matrix_from_metadata(
    rows: Sequence[Mapping[str, Any]], metadata: Mapping[str, Any]
) -> np.ndarray:
    numeric_columns = list(metadata["numeric_columns"])
    numeric = np.asarray(
        [
            [float(row.get(column, math.nan)) for column in numeric_columns]
            for row in rows
        ],
        dtype=np.float32,
    )
    means = np.asarray(
        [float(metadata["numeric_means"].get(column, 0.0)) for column in numeric_columns],
        dtype=np.float32,
    )
    stds = np.asarray(
        [float(metadata["numeric_stds"].get(column, 1.0)) or 1.0 for column in numeric_columns],
        dtype=np.float32,
    )
    parts = [(np.nan_to_num(numeric, nan=0.0) - means) / stds]

    missing_columns = list(metadata.get("missing_flag_columns") or [])
    if missing_columns:
        indices = [numeric_columns.index(column) for column in missing_columns]
        parts.append(np.isnan(numeric[:, indices]).astype(np.float32))

    for column in metadata.get("categorical_columns") or []:
        levels = [str(level) for level in metadata["category_levels"][column]]
        level_to_index = {level: index for index, level in enumerate(levels)}
        one_hot = np.zeros((len(rows), len(levels)), dtype=np.float32)
        for row_index, row in enumerate(rows):
            value = str(row.get(column, "")).strip() or "__missing__"
            if value not in level_to_index:
                value = "__other__"
            one_hot[row_index, level_to_index[value]] = 1.0
        parts.append(one_hot)
    return np.concatenate(parts, axis=1).astype(np.float32)


def standardize_embedding(
    values: np.ndarray, metadata: Mapping[str, Any]
) -> np.ndarray:
    columns = list(metadata["embedding_columns"])
    if values.shape[1] != len(columns):
        raise ValueError(
            f"Embedding dimension mismatch: got {values.shape[1]}, expected {len(columns)}"
        )
    means = np.asarray(
        [float(metadata["numeric_means"].get(column, 0.0)) for column in columns],
        dtype=np.float32,
    )
    stds = np.asarray(
        [float(metadata["numeric_stds"].get(column, 1.0)) or 1.0 for column in columns],
        dtype=np.float32,
    )
    return ((np.nan_to_num(values, nan=0.0) - means) / stds).astype(np.float32)
