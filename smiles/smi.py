"""Export successful compiled candidates in two-column SMILES format."""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any


CANDIDATE_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def export_smi_document(document: dict[str, Any], output_path: Path) -> dict[str, Any]:
    """Write `isomeric_smiles<TAB>candidate_id` without a header."""
    candidates = document.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("input JSON must contain a candidates array")

    lines: list[str] = []
    skipped_failed_count = 0
    duplicate_count = 0
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise ValueError(f"candidate at index {index} must be an object")
        status = candidate.get("structure_status")
        if status == "FAILED":
            skipped_failed_count += 1
            continue
        if status != "SUCCESS":
            raise ValueError(
                f"candidate at index {index} has invalid structure_status: {status!r}"
            )

        smiles = candidate.get("isomeric_smiles")
        candidate_id = candidate.get("candidate_id")
        if not isinstance(smiles, str) or not smiles or any(
            separator in smiles for separator in ("\t", "\r", "\n")
        ):
            raise ValueError(f"candidate at index {index} has invalid isomeric_smiles")
        if not isinstance(candidate_id, str) or not CANDIDATE_ID_PATTERN.fullmatch(
            candidate_id
        ):
            raise ValueError(f"candidate at index {index} has invalid candidate_id")
        try:
            smiles.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError(
                f"candidate at index {index} has non-ASCII isomeric_smiles"
            ) from exc

        lines.append(f"{smiles}\t{candidate_id}\n")
        if "structure_duplicate_of" in candidate:
            duplicate_count += 1

    _write_text_atomic(output_path, "".join(lines))
    return {
        "output_path": str(output_path.resolve()),
        "format": "SMILES_TAB_CANDIDATE_ID",
        "header": False,
        "input_candidate_count": len(candidates),
        "exported_count": len(lines),
        "skipped_failed_count": skipped_failed_count,
        "included_structure_duplicate_count": duplicate_count,
    }


def export_smi_file(input_path: Path, output_path: Path) -> dict[str, Any]:
    with input_path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict):
        raise ValueError("input JSON root must be an object")
    return export_smi_document(document, output_path)


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="ascii", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
