"""Adapt open custom modifications to Jiayifilter's frozen input contract.

The frozen model accepts a full modified-peptide SMILES and a fixed-width
event vector.  It does not accept arbitrary custom JSON directly.  This module
is the boundary that keeps custom metadata auditable while reducing it to the
model's stable macro/position/change features.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from rdkit import Chem

from filtering.features import (
    MACRO_COLUMNS,
    Event,
    SELECTED_NAMES,
    build_event_features_from_events,
)


ADAPTER_VERSION = "1.0"
CHANGE_NAMES = frozenset({"backbone", "charge", "mass", "stereochemistry", "topology"})
TERMINAL_ALIASES = {
    "N": "N-terminus",
    "N_TERMINUS": "N-terminus",
    "N-TERMINUS": "N-terminus",
    "N TERMINUS": "N-terminus",
    "C": "C-terminus",
    "C_TERMINUS": "C-terminus",
    "C-TERMINUS": "C-terminus",
    "C TERMINUS": "C-terminus",
}
IDENTIFIER_RE = re.compile(r"[^A-Z0-9]+")
POSITION_RE = re.compile(r"\d+")


class CandidateAdaptationError(ValueError):
    """A candidate cannot be represented safely by the frozen model."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AdaptedCandidate:
    candidate: dict[str, Any]
    event_features: dict[str, Any]


@dataclass(frozen=True)
class AdaptedChemicalEntity:
    isomeric_smiles: str
    structure_key: str
    modification_events: list[dict[str, Any]]
    event_features: dict[str, Any]
    warnings: list[str]


def is_event_backed_candidate(candidate: Mapping[str, Any]) -> bool:
    """Whether a candidate asks for the open event/SMILES adapter path."""
    if isinstance(candidate.get("operation"), Mapping) or isinstance(
        candidate.get("operations"), list
    ):
        return False
    events = candidate.get("modification_events")
    if isinstance(events, list):
        return True
    event = candidate.get("modification_event")
    return isinstance(event, Mapping)


def _clean_text(value: Any) -> str:
    return " ".join(str(value).strip().split()) if value is not None else ""


def _identifier(value: Any, *, fallback: str) -> str:
    cleaned = IDENTIFIER_RE.sub("_", _clean_text(value).upper()).strip("_")
    if not cleaned:
        return fallback
    if cleaned[0].isdigit():
        cleaned = f"CUSTOM_{cleaned}"
    return cleaned[:80]


def _canonical_macro(value: Any, warnings: list[str]) -> str:
    macro = _identifier(value, fallback="UNKNOWN_OR_UNRESOLVED")
    if macro in MACRO_COLUMNS:
        return macro
    warnings.append(f"unknown macro category {macro!r} was mapped to UNKNOWN_OR_UNRESOLVED")
    return "UNKNOWN_OR_UNRESOLVED"


def _canonical_changes(event: Mapping[str, Any], warnings: list[str]) -> tuple[str, ...]:
    raw = event.get("changes", ())
    values: list[Any]
    if isinstance(raw, Mapping):
        values = [name for name, enabled in raw.items() if bool(enabled)]
    elif isinstance(raw, str):
        values = raw.replace(",", " ").split()
    elif isinstance(raw, Sequence):
        values = list(raw)
    else:
        values = []
    for name in CHANGE_NAMES:
        if event.get(f"changes_{name}") is True:
            values.append(name)
    changes: list[str] = []
    for value in values:
        name = _clean_text(value).lower()
        if name in CHANGE_NAMES and name not in changes:
            changes.append(name)
        elif name:
            warnings.append(f"unknown change flag {name!r} was ignored")
    return tuple(changes)


def _position_values(value: Any, length: int) -> int | tuple[int, ...] | str | None:
    if value is None or value == "":
        return None
    if isinstance(value, Mapping):
        if "position" in value:
            return _position_values(value["position"], length)
        if "positions" in value:
            return _position_values(value["positions"], length)
        kind = _clean_text(value.get("kind")).upper()
        if kind in {"N_TERMINUS", "C_TERMINUS"}:
            return TERMINAL_ALIASES[kind]
        raise CandidateAdaptationError("INVALID_EVENT_POSITION", "position object needs position(s) or a terminal kind")
    if isinstance(value, bool):
        raise CandidateAdaptationError("INVALID_EVENT_POSITION", "event position must not be boolean")
    if isinstance(value, int):
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = []
        for item in value:
            parsed = _position_values(item, length)
            if isinstance(parsed, int):
                values.append(parsed)
            elif isinstance(parsed, tuple):
                values.extend(parsed)
            elif isinstance(parsed, str):
                if values:
                    raise CandidateAdaptationError(
                        "INVALID_EVENT_POSITION", "terminal and residue positions cannot share one event"
                    )
                return parsed
            elif parsed is not None:
                raise CandidateAdaptationError("INVALID_EVENT_POSITION", "unsupported event position")
    elif isinstance(value, str):
        compact = _clean_text(value).upper()
        if compact in TERMINAL_ALIASES:
            return TERMINAL_ALIASES[compact]
        values = [int(item) for item in POSITION_RE.findall(compact)]
        if not values:
            raise CandidateAdaptationError(
                "INVALID_EVENT_POSITION", "position must be a residue index, terminal label, or index list"
            )
    else:
        raise CandidateAdaptationError("INVALID_EVENT_POSITION", "unsupported event position type")
    if not values:
        return None
    if any(value < 1 or value > length for value in values):
        raise CandidateAdaptationError(
            "EVENT_POSITION_OUT_OF_RANGE", f"event positions must be between 1 and {length}"
        )
    unique = tuple(dict.fromkeys(values))
    return unique[0] if len(unique) == 1 else unique


def _canonical_event(
    raw: Mapping[str, Any], parent_sequence: str, index: int
) -> tuple[Event, dict[str, Any], list[str]]:
    warnings: list[str] = []
    macro = _canonical_macro(raw.get("macro_category"), warnings)
    custom_spec = raw.get("custom_spec")
    name = _identifier(
        raw.get("normalized_modification_name", raw.get("normalized_name", raw.get("name"))),
        fallback=f"CUSTOM_MODIFICATION_{index + 1}",
    )
    default_status = "SELECTED" if name in SELECTED_NAMES and custom_spec is None else "CUSTOM"
    subtype_status = _identifier(
        raw.get("subtype_status"), fallback=default_status
    )
    if subtype_status not in {"SELECTED", "CUSTOM", "UNRESOLVED"}:
        warnings.append(f"unknown subtype status {subtype_status!r} was treated as UNRESOLVED")
        subtype_status = "UNRESOLVED"
    if subtype_status == "SELECTED" and name not in SELECTED_NAMES:
        warnings.append(f"unselected name {name!r} was treated as CUSTOM")
        subtype_status = "CUSTOM"
    if subtype_status == "CUSTOM" and not isinstance(custom_spec, Mapping):
        raise CandidateAdaptationError(
            "MISSING_CUSTOM_SPEC", "CUSTOM events require a structured custom_spec object"
        )
    if subtype_status == "UNRESOLVED":
        macro = "UNKNOWN_OR_UNRESOLVED"
    position = _position_values(
        raw.get("positions", raw.get("position")), len(parent_sequence)
    )
    position_scope = _identifier(raw.get("position_scope"), fallback="UNPOSITIONED")
    if position is None and position_scope in TERMINAL_ALIASES:
        position = TERMINAL_ALIASES[position_scope]
    changes = _canonical_changes(raw, warnings)
    confidence = _clean_text(raw.get("confidence")).lower()
    if confidence not in {"high", "low"}:
        confidence = "low" if subtype_status != "SELECTED" else "high"
    requires_manual_review = bool(
        raw.get("requires_manual_review", subtype_status != "SELECTED")
    )
    if macro == "UNKNOWN_OR_UNRESOLVED":
        confidence = "low"
        requires_manual_review = True

    normalized = {
        "taxonomy_version": _clean_text(raw.get("taxonomy_version")) or ADAPTER_VERSION,
        "macro_category": macro,
        "normalized_name": name,
        "subtype_status": subtype_status,
        "changes": list(changes),
        "position": position,
        "position_scope": position_scope,
        "before_modification": _clean_text(raw.get("before_modification", raw.get("before"))),
        "after_modification": _clean_text(raw.get("after_modification", raw.get("after"))),
        "chain": _clean_text(raw.get("chain")),
        "confidence": confidence,
        "requires_manual_review": requires_manual_review,
        "structure_status": _clean_text(raw.get("structure_status")) or "CUSTOM_COMPILABLE",
        "custom_spec": copy.deepcopy(dict(custom_spec)) if isinstance(custom_spec, Mapping) else None,
    }
    return (
        Event(
            name=name,
            macro=macro,
            position=position,
            before=normalized["before_modification"],
            after=normalized["after_modification"],
            changes=changes,
            confidence=confidence,
            requires_manual_review=requires_manual_review,
            chain=normalized["chain"],
        ),
        normalized,
        warnings,
    )


def _event_payloads(candidate: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    multiple = candidate.get("modification_events")
    if isinstance(multiple, list):
        if not multiple or not all(isinstance(event, Mapping) for event in multiple):
            raise CandidateAdaptationError(
                "INVALID_MODIFICATION_EVENTS", "modification_events must be a non-empty object array"
            )
        return list(multiple)
    single = candidate.get("modification_event")
    if isinstance(single, Mapping):
        return [single]
    raise CandidateAdaptationError(
        "MISSING_MODIFICATION_EVENTS", "custom candidates require modification_event or modification_events"
    )


def _canonical_smiles(value: Any) -> tuple[str, str]:
    if not isinstance(value, str) or not value.strip():
        raise CandidateAdaptationError(
            "MISSING_ISOMERIC_SMILES", "custom candidates require a full modified-peptide isomeric_smiles"
        )
    molecule = Chem.MolFromSmiles(value)
    if molecule is None:
        raise CandidateAdaptationError("INVALID_ISOMERIC_SMILES", "RDKit could not parse isomeric_smiles")
    if len(Chem.GetMolFrags(molecule)) != 1:
        raise CandidateAdaptationError(
            "DISCONNECTED_STRUCTURE", "custom candidate must contain exactly one covalent structure"
        )
    smiles = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    round_trip = Chem.MolFromSmiles(smiles)
    if round_trip is None or Chem.MolToSmiles(round_trip, canonical=True, isomericSmiles=True) != smiles:
        raise CandidateAdaptationError(
            "SMILES_ROUND_TRIP_FAILED", "canonical isomeric SMILES did not survive an RDKit round trip"
        )
    return smiles, hashlib.sha256(smiles.encode("ascii")).hexdigest()


def _custom_candidate_id(
    parent_sequence: str, smiles: str, events: Sequence[Mapping[str, Any]]
) -> str:
    payload = json.dumps(list(events), ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(
        f"jiayifilter-custom-v{ADAPTER_VERSION}\n{parent_sequence}\n{smiles}\n{payload}".encode("ascii")
    ).hexdigest()


def adapt_event_backed_candidate(
    raw_candidate: Mapping[str, Any], parent_sequence: str
) -> AdaptedCandidate:
    """Validate and normalize an open custom candidate for frozen-model inference.

    A valid candidate needs a standard parent sequence, a complete modified
    peptide SMILES, and one or more structured events.  The adapter deliberately
    cannot infer a molecular graph from a natural-language custom description.
    """
    if not isinstance(parent_sequence, str) or not parent_sequence:
        raise CandidateAdaptationError("MISSING_PARENT_SEQUENCE", "parent_sequence is required")
    candidate = copy.deepcopy(dict(raw_candidate))
    display_sequence = candidate.get("display_sequence")
    if not isinstance(display_sequence, str) or not display_sequence.strip():
        candidate["display_sequence"] = parent_sequence
    structure_status = candidate.get("structure_status")
    if structure_status not in {None, "SUCCESS"}:
        raise CandidateAdaptationError(
            "STRUCTURE_NOT_SUCCESS", "custom candidate structure_status must be SUCCESS when supplied"
        )
    smiles, structure_key = _canonical_smiles(candidate.get("isomeric_smiles"))
    supplied_key = candidate.get("structure_key")
    if supplied_key is not None and supplied_key != structure_key:
        raise CandidateAdaptationError(
            "STRUCTURE_KEY_MISMATCH", "structure_key does not match canonical isomeric_smiles"
        )

    events: list[Event] = []
    normalized_events: list[dict[str, Any]] = []
    warnings: list[str] = []
    for index, payload in enumerate(_event_payloads(candidate)):
        event, normalized, event_warnings = _canonical_event(payload, parent_sequence, index)
        events.append(event)
        normalized_events.append(normalized)
        warnings.extend(event_warnings)
    features = build_event_features_from_events(parent_sequence, events)

    candidate["parent_sequence"] = parent_sequence
    candidate["isomeric_smiles"] = smiles
    candidate["structure_key"] = structure_key
    candidate["structure_status"] = "SUCCESS"
    candidate["modification_events"] = normalized_events
    candidate.pop("modification_event", None)
    supplied_id = candidate.get("candidate_id")
    if not isinstance(supplied_id, str) or not supplied_id.strip():
        candidate["candidate_id"] = _custom_candidate_id(parent_sequence, smiles, normalized_events)
        candidate_id_source = "ADAPTER_DERIVED"
    else:
        candidate["candidate_id"] = supplied_id.strip()
        candidate_id_source = "CALLER_SUPPLIED"
    candidate["input_adapter"] = {
        "name": "jiayifilter_event_adapter",
        "version": ADAPTER_VERSION,
        "mode": "EVENT_BACKED_CUSTOM",
        "candidate_id_source": candidate_id_source,
        "warnings": list(dict.fromkeys(warnings)),
    }
    return AdaptedCandidate(candidate=candidate, event_features=features)


def adapt_chemical_entity(
    *,
    parent_sequence: str,
    isomeric_smiles: Any,
    modification_events: Sequence[Mapping[str, Any]],
) -> AdaptedChemicalEntity:
    """Normalize an exact parent/candidate graph and its complete event history."""
    if not isinstance(parent_sequence, str) or not parent_sequence:
        raise CandidateAdaptationError("MISSING_PARENT_SEQUENCE", "parent_sequence is required")
    if not modification_events or not all(
        isinstance(event, Mapping) for event in modification_events
    ):
        raise CandidateAdaptationError(
            "INVALID_MODIFICATION_EVENTS",
            "modification_events must be a non-empty object array",
        )
    smiles, structure_key = _canonical_smiles(isomeric_smiles)
    events: list[Event] = []
    normalized_events: list[dict[str, Any]] = []
    warnings: list[str] = []
    for index, payload in enumerate(modification_events):
        event, normalized, event_warnings = _canonical_event(payload, parent_sequence, index)
        events.append(event)
        normalized_events.append(normalized)
        warnings.extend(event_warnings)
    return AdaptedChemicalEntity(
        isomeric_smiles=smiles,
        structure_key=structure_key,
        modification_events=normalized_events,
        event_features=build_event_features_from_events(parent_sequence, events),
        warnings=list(dict.fromkeys(warnings)),
    )
