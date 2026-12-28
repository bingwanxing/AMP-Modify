"""Jiayifilter-compatible modification event metadata for generated candidates."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
TAXONOMY_PATH = Path(os.environ.get("AMP_GENERATION_ASSETS_ROOT", ROOT)) / "rules" / "modification_taxonomy.v1.json"


def _load_taxonomy() -> dict[str, Any]:
    with TAXONOMY_PATH.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict) or not isinstance(value.get("modifications"), dict):
        raise ValueError(f"invalid modification taxonomy: {TAXONOMY_PATH}")
    return value


TAXONOMY = _load_taxonomy()
MODIFICATION_METADATA = TAXONOMY["modifications"]


def modification_metadata(modification_type: str) -> dict[str, Any]:
    try:
        return MODIFICATION_METADATA[modification_type]
    except KeyError as exc:
        raise ValueError(f"unknown modification taxonomy type: {modification_type}") from exc


def _position_scope(operation: dict[str, Any], declared_scope: str) -> str:
    if operation["type"] == "LIPIDATION":
        return (
            "N_TERMINUS"
            if operation["attachment_site"]["kind"] == "N_TERMINUS"
            else "INTERNAL"
        )
    return declared_scope


def _custom_spec(operation: dict[str, Any], selected: bool) -> dict[str, Any] | None:
    if selected:
        return None
    kind = (
        "CUSTOM_TOPOLOGY"
        if operation["type"]
        in {
            "HYDROCARBON_STAPLE",
            "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION",
        }
        else "CUSTOM_BACKBONE"
    )
    return {
        "kind": kind,
        "description": f"Versioned executable template for {operation['type']}",
        "parameters": {
            key: value for key, value in operation.items() if key != "type"
        },
    }


def _positions(operation: dict[str, Any]) -> Any:
    if "positions" in operation:
        return list(operation["positions"])
    if "position" in operation:
        return operation["position"]
    if "cysteine_positions" in operation:
        return list(operation["cysteine_positions"])
    if operation["type"] == "LACTAM_BRIDGE":
        return [operation["amine_position"], operation["carboxyl_position"]]
    if operation["type"] == "LIPIDATION":
        site = operation["attachment_site"]
        return "N_TERMINUS" if site["kind"] == "N_TERMINUS" else site["position"]
    return None


def modification_event_from_operation(operation: dict[str, Any]) -> dict[str, Any]:
    """Build stable event metadata without changing the executable operation."""
    modification_type = operation.get("type")
    if not isinstance(modification_type, str):
        raise ValueError("operation type is required for event metadata")
    metadata = modification_metadata(modification_type)
    event = {
        "taxonomy_version": TAXONOMY["taxonomy_version"],
        "macro_category": metadata["macro_category"],
        "normalized_name": metadata["normalized_name"],
        "subtype_status": "SELECTED" if metadata["selected"] else "CUSTOM",
        "changes": list(metadata["changes"]),
        "position_scope": _position_scope(operation, metadata["position_scope"]),
        "structure_status": "KNOWN_OPERATION",
        "custom_spec": _custom_spec(operation, bool(metadata["selected"])),
    }
    positions = _positions(operation)
    if positions is not None:
        event["positions"] = positions
    return event
