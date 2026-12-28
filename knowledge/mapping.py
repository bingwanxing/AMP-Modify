"""Explicit V6 source-record to generator-operation mappings."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from generation.validator import GenerationRuleValidator, canonical_json


STANDARD_SEQUENCE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{5,100}$")
POSITION_PAIR = re.compile(r"position1=([0-9]+);position2=([0-9]+)$")
LIPID_IDS = {
    "C8": "OCTANOYL_C8",
    "C10": "DECANOYL_C10",
    "C12": "DODECANOYL_C12",
    "C14": "TETRADECANOYL_C14",
    "C16": "HEXADECANOYL_C16",
}


@dataclass(frozen=True)
class MappingResult:
    status: str
    operation: dict[str, Any] | None
    parent_sequence: str | None
    was_reoriented: bool = False
    limitations: tuple[str, ...] = ()
    exclusion_reasons: tuple[str, ...] = ()


def canonical_signature(raw: str | None) -> str:
    events = json.loads(raw or "[]")
    return canonical_json(sorted(events, key=canonical_json))


def canonical_sequence(raw: str | None) -> str | None:
    if raw is None:
        return None
    sequence = raw.strip().upper()
    return sequence if STANDARD_SEQUENCE.fullmatch(sequence) else None


def _signature_difference(row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    parent = json.loads(row.get("parent_modification_signature") or "[]")
    modified = json.loads(row.get("modified_modification_signature") or "[]")
    parent_counts = Counter(canonical_json(event) for event in parent)
    modified_counts = Counter(canonical_json(event) for event in modified)
    added = [json.loads(value) for value in (modified_counts - parent_counts).elements()]
    removed = [json.loads(value) for value in (parent_counts - modified_counts).elements()]
    return added, removed


def _map_dbaasp_event(event: dict[str, Any], sequence: str) -> dict[str, Any] | None:
    name = event.get("name")
    position = event.get("position")
    if name == "C_TERMINAL_AMIDATION":
        if event.get("after") == "AMD" and position == "C-terminus":
            return {"type": "C_TERMINAL_AMIDATION"}
        return None
    if name == "N_TERMINAL_ACETYLATION":
        if event.get("after") == "ACT" and position == "N-terminus":
            return {"type": "N_TERMINAL_ACETYLATION"}
        return None
    if name == "D_AMINO_ACID":
        if isinstance(position, int) and 1 <= position <= len(sequence) and event.get("before") == sequence[position - 1]:
            return {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [position]}
        return None
    if name == "LIPIDATION":
        lipid_id = LIPID_IDS.get(event.get("after"))
        if lipid_id is not None and position == "N-terminus":
            return {
                "type": "LIPIDATION",
                "attachment_site": {"kind": "N_TERMINUS"},
                "lipid_id": lipid_id,
            }
        return None
    if name == "DISULFIDE_BOND" and isinstance(position, str):
        match = POSITION_PAIR.fullmatch(position)
        if match:
            return {
                "type": "DISULFIDE_BOND",
                "cysteine_positions": sorted([int(match.group(1)), int(match.group(2))]),
            }
        return None
    if name == "HEAD_TO_TAIL_CYCLIZATION":
        return {"type": "HEAD_TO_TAIL_CYCLIZATION"}
    # V6 DBAASP N-methylation rows describe terminal groups, not the current
    # single backbone-amide N_METHYLATION operation.
    return None


def map_dbaasp_row(
    row: dict[str, Any], validator: GenerationRuleValidator
) -> MappingResult:
    sequence = canonical_sequence(row.get("parent_display_sequence"))
    if sequence is None:
        return MappingResult("EXCLUDED", None, None, exclusion_reasons=("INPUT_INCOMPATIBLE",))
    try:
        added, removed = _signature_difference(row)
    except (TypeError, ValueError, json.JSONDecodeError):
        return MappingResult("EXCLUDED", None, sequence, exclusion_reasons=("INVALID_SIGNATURE",))
    if removed or len(added) != 1:
        return MappingResult(
            "EXCLUDED", None, sequence, exclusion_reasons=("NOT_SINGLE_ADDED_EVENT",)
        )
    operation = _map_dbaasp_event(added[0], sequence)
    if operation is None:
        reason = "UNSUPPORTED_MECHANISM" if added[0].get("name") == "PEGYLATION" else "UNSUPPORTED_PARAMETER"
        return MappingResult("EXCLUDED", None, sequence, exclusion_reasons=(reason,))
    try:
        operation = validator.normalize_operation(sequence, operation)
    except (KeyError, TypeError, ValueError):
        return MappingResult(
            "EXCLUDED", None, sequence, exclusion_reasons=("OPERATION_VALIDATION_FAILED",)
        )
    return MappingResult("NORMALIZED", operation, sequence)


def _supplement_operation(row: dict[str, Any], sequence: str) -> tuple[dict[str, Any] | None, bool, tuple[str, ...]]:
    modification_class = row.get("modification_class")
    reoriented = False
    limitations: tuple[str, ...] = ()
    operation: dict[str, Any] | None = None
    if modification_class == "amidation":
        operation = {"type": "C_TERMINAL_AMIDATION"}
    elif modification_class == "C-terminal deamidation":
        operation = {"type": "C_TERMINAL_AMIDATION"}
        reoriented = True
    elif modification_class == "N-terminal acetylation":
        operation = {"type": "N_TERMINAL_ACETYLATION"}
    elif modification_class == "C8-C14 disulfide bond removal (Rana-box ring opening)":
        operation = {"type": "DISULFIDE_BOND", "cysteine_positions": [8, 14]}
        reoriented = True
        limitations = ("SHARED_C_TERMINAL_AMIDATION",)
    elif modification_class == "D-amino acid substitution" and row.get("positions") == "D-Lys13":
        operation = {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [13]}
        limitations = ("SHARED_C_TERMINAL_AMIDATION",)
    elif modification_class == "N-methyl amino acid substitution":
        match = re.fullmatch(r"(?:N-methyl-)?[A-Za-z]+([0-9]+)", str(row.get("positions") or ""))
        if match:
            operation = {"type": "N_METHYLATION", "position": int(match.group(1))}
            limitations = ("SHARED_TERMINAL_MODIFICATIONS",)
    elif modification_class in {"N-terminal octanoylation", "K8 side-chain octanoylation", "side-chain octanoylation"}:
        site = {"kind": "N_TERMINUS"}
        if modification_class == "K8 side-chain octanoylation":
            site = {"kind": "LYS_SIDECHAIN", "position": 8}
        elif modification_class == "side-chain octanoylation":
            site = {"kind": "LYS_SIDECHAIN", "position": 1}
        operation = {"type": "LIPIDATION", "attachment_site": site, "lipid_id": "OCTANOYL_C8"}
        limitations = ("SHARED_C_TERMINAL_AMIDATION",)
    return operation, reoriented, limitations


def map_supplement_row(
    row: dict[str, Any], validator: GenerationRuleValidator
) -> MappingResult:
    modification_class = row.get("modification_class")
    if modification_class in {"C-terminal amidation", "residue substitution / cyclization", "terminal/residue modification"}:
        return MappingResult("QUARANTINED", None, None, exclusion_reasons=("AMBIGUOUS_SOURCE_ANNOTATION",))
    source_parent = row.get("parent_sequence_normalized")
    source_modified = row.get("modified_sequence_normalized")
    operation, reoriented, limitations = _supplement_operation(row, "")
    sequence = canonical_sequence(source_modified if reoriented else source_parent)
    if operation is None:
        return MappingResult("EXCLUDED", None, sequence, exclusion_reasons=("UNSUPPORTED_SUPPLEMENT_CLASS",))
    if sequence is None:
        return MappingResult("EXCLUDED", None, None, reoriented, limitations, ("INPUT_INCOMPATIBLE",))
    try:
        normalized = validator.normalize_operation(sequence, operation)
    except (KeyError, TypeError, ValueError):
        return MappingResult(
            "EXCLUDED", None, sequence, reoriented, limitations, ("OPERATION_VALIDATION_FAILED",)
        )
    status = "NORMALIZED_WITH_LIMITATIONS" if limitations else "NORMALIZED"
    return MappingResult(status, normalized, sequence, reoriented, limitations)
