"""Consolidate Exp-4 structures, operations, taxonomy events, and literature checks."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from generation.modification_events import modification_event_from_operation


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "reviewer_experiments" / "structure_verification"
CASE_IDS = ("C4", "C6", "C7", "C8", "C10")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _relative(path: str | None) -> str | None:
    if not path:
        return None
    candidate = Path(path)
    if not candidate.is_absolute():
        return path
    try:
        return candidate.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path


def _modification_records(operations: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    return [
        {
            "role": role,
            "operation": copy.deepcopy(operation),
            "event": modification_event_from_operation(operation),
        }
        for operation in operations
    ]


def consolidate(output: Path = OUTPUT) -> dict[str, Any]:
    manifest = _read_json(ROOT / "single_agent" / "examples" / "literature_case_recall.json")
    structures = _read_json(output / "current_structures.json")
    verification = _read_json(output / "exact_verification.json")
    manifest_by_id = {case["case_id"]: case for case in manifest["cases"]}
    structure_by_id = {case["case_id"]: case for case in structures["cases"]}
    verification_by_id = {case["case_id"]: case for case in verification["cases"]}

    records = []
    for case_id in CASE_IDS:
        case = manifest_by_id[case_id]
        structure = structure_by_id[case_id]
        check = verification_by_id[case_id]
        inherited = copy.deepcopy(case.get("inherited_operations", []))
        target = copy.deepcopy(case["expected_operations"])
        modifications = [
            *_modification_records(inherited, "inherited"),
            *_modification_records(target, "target"),
        ]
        author_smiles = check.get("author_smiles")
        records.append({
            "case_id": case_id,
            "parent_name": case["parent_name"],
            "modified_name": case["modified_name"],
            "parent_sequence": case["parent_sequence"],
            "parent_termini": case["parent_termini"],
            "target_family": case.get("target_family"),
            "literature_effect_direction": case.get("literature_effect_direction"),
            "structures": {
                "compiled_parent_with_inherited_modifications_smiles": structure.get("parent_smiles"),
                "compiled_modified_smiles": structure.get("modified_smiles", check.get("compiled_smiles")),
                "author_modified_smiles": author_smiles,
                "author_canonical_smiles": check.get("author_canonical_smiles"),
                "compiled_canonical_smiles": check.get("compiled_canonical_smiles"),
                "modified_formula": check.get("compiled_formula", structure.get("modified_formula")),
                "structure_key": structure.get("structure_key"),
            },
            "modifications": {
                "inherited_operations": inherited,
                "target_operations": target,
                "all_operations": [*copy.deepcopy(inherited), *copy.deepcopy(target)],
                "events": modifications,
            },
            "literature_validation": {
                "verdict": check["verdict"],
                "source_doi": check.get("source_doi"),
                "source_location": check.get("source_location"),
                "source_evidence": check.get("source_evidence"),
                "exact_isomeric_smiles_match": check.get("exact_isomeric_smiles_match"),
                "full_atom_graph_match_ignoring_chirality_and_hydrogen_site": check.get(
                    "full_atom_graph_match_ignoring_chirality_and_hydrogen_site"),
                "chiral_center_mismatches": check.get("chiral_center_mismatches", []),
                "hydrogen_site_mismatches": check.get("hydrogen_site_mismatches", []),
                "author_specified_double_bond_stereo": check.get(
                    "author_specified_double_bond_stereo", []),
                "compiled_specified_double_bond_stereo": check.get(
                    "compiled_specified_double_bond_stereo", []),
                "compiled_average_mass": check.get("compiled_average_mass"),
                "reported_average_mass": check.get("reported_calculated_mass", check.get("reported_mass")),
                "caveat": check.get("caveat"),
                "source_file": _relative(check.get("source_file")),
                "source_image": _relative(check.get("source_image")),
                "compiled_image": _relative(structure.get("image")),
                "author_structure_image": _relative(check.get("author_image")),
            },
        })

    document = {
        "schema_version": "1.0",
        "dataset": "Exp-4 literature structure and modification-event records",
        "case_ids": list(CASE_IDS),
        "event_source": "generation.modification_events.modification_event_from_operation",
        "rdkit_version": structures.get("rdkit_version"),
        "production_templates_changed": verification.get("production_templates_changed", False),
        "cases": records,
    }
    (output / "unified_structures_events.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return document


if __name__ == "__main__":
    result = consolidate()
    print(f"Wrote {len(result['cases'])} cases to "
          f"{OUTPUT / 'unified_structures_events.json'}")
