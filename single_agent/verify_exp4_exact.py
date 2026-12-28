"""Compare compiled literature structures with primary, author-supplied structures.

The ACS CSV files in structure_verification/sources are the unmodified .s002
supplements. This audit does not change the templates used by ongoing searches.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Descriptors, Draw, rdMolDescriptors


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "reviewer_experiments" / "structure_verification"
AUTHOR_ROWS = {
    "C4": ("CEC-2-9", 1, "10.1021/acs.jmedchem.4c02852.s002", 52893314),
    "C8": ("cyclic IDR-1018 (C2)", 2, "10.1021/acs.jmedchem.0c00303.s002", 24319111),
    "C10": ("BUFT-2C8", 1, "10.1021/acs.jmedchem.5c01258.s002", 57152827),
}


def compare_author_structure(case_id: str, compiled_smiles: str, source_dir: Path) -> dict:
    name, smiles_col, doi, file_id = AUTHOR_ROWS[case_id]
    path = source_dir / f"{case_id}_author_smiles.csv"
    with path.open(encoding="utf-8", errors="replace", newline="") as handle:
        matches = [row for row in csv.reader(handle) if row and row[0] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {name} in {path}: found {len(matches)}")

    author_smiles = matches[0][smiles_col]
    author = Chem.MolFromSmiles(author_smiles)
    compiled = Chem.MolFromSmiles(compiled_smiles)
    if author is None or compiled is None:
        raise ValueError(f"RDKit rejected {case_id} author or compiled SMILES")

    author_canonical = Chem.MolToSmiles(author)
    compiled_canonical = Chem.MolToSmiles(compiled)
    mapping = author.GetSubstructMatch(compiled, useChirality=False)
    full_graph_match = (len(mapping) == author.GetNumAtoms() == compiled.GetNumAtoms()
                        and author.GetNumBonds() == compiled.GetNumBonds())
    stereo_mismatches = []
    hydrogen_mismatches = []
    if full_graph_match:
        for index, author_index in enumerate(mapping):
            left, right = compiled.GetAtomWithIdx(index), author.GetAtomWithIdx(author_index)
            if left.HasProp("_CIPCode") and right.HasProp("_CIPCode"):
                if left.GetProp("_CIPCode") != right.GetProp("_CIPCode"):
                    stereo_mismatches.append({"compiled_atom": index, "author_atom": author_index,
                                              "compiled_CIP": left.GetProp("_CIPCode"),
                                              "author_CIP": right.GetProp("_CIPCode")})
            if left.GetTotalNumHs() != right.GetTotalNumHs():
                hydrogen_mismatches.append({"compiled_atom": index, "author_atom": author_index,
                                            "element": left.GetSymbol(),
                                            "compiled_H": left.GetTotalNumHs(),
                                            "author_H": right.GetTotalNumHs()})

    author_double = [str(bond.GetStereo()) for bond in author.GetBonds()
                     if bond.GetBondType() == Chem.BondType.DOUBLE
                     and bond.GetStereo() != Chem.BondStereo.STEREONONE]
    compiled_double = [str(bond.GetStereo()) for bond in compiled.GetBonds()
                       if bond.GetBondType() == Chem.BondType.DOUBLE
                       and bond.GetStereo() != Chem.BondStereo.STEREONONE]
    if author_canonical == compiled_canonical:
        verdict = "exact_author_smiles"
    elif case_id == "C4" and full_graph_match and len(stereo_mismatches) == 2:
        verdict = "proxy_staple_stereochemistry"
    elif (case_id == "C10" and full_graph_match and not stereo_mismatches
          and author_canonical.replace("c1cnc[nH]1", "c1c[nH]cn1") == compiled_canonical):
        verdict = "histidine_tautomer_only_not_exact_smiles"
    else:
        verdict = "mismatch_unresolved"

    return {
        "case_id": case_id, "verdict": verdict, "source_doi": doi,
        "source_file": str(path), "source_figshare_file_id": file_id,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_compound": name, "author_smiles": author_smiles,
        "compiled_smiles": compiled_smiles,
        "author_canonical_smiles": author_canonical,
        "compiled_canonical_smiles": compiled_canonical,
        "exact_isomeric_smiles_match": author_canonical == compiled_canonical,
        "full_atom_graph_match_ignoring_chirality_and_hydrogen_site": full_graph_match,
        "author_formula": rdMolDescriptors.CalcMolFormula(author),
        "compiled_formula": rdMolDescriptors.CalcMolFormula(compiled),
        "author_average_mass": round(Descriptors.MolWt(author), 3),
        "compiled_average_mass": round(Descriptors.MolWt(compiled), 3),
        "chiral_center_mismatches": stereo_mismatches,
        "hydrogen_site_mismatches": hydrogen_mismatches,
        "author_specified_double_bond_stereo": author_double,
        "compiled_specified_double_bond_stereo": compiled_double,
    }


def verify(output: Path = OUTPUT) -> dict:
    cases = {case["case_id"]: case for case in json.loads(
        (output / "current_structures.json").read_text(encoding="utf-8"))["cases"]}
    results = []
    for case_id in ("C4", "C8", "C10"):
        results.append(compare_author_structure(
            case_id, cases[case_id]["modified_smiles"], output / "sources"))

    c6 = Chem.MolFromSmiles(cases["C6"]["modified_smiles"])
    results.append({
        "case_id": "C6", "verdict": "topology_supported_no_author_smiles",
        "source_doi": "10.3390/biom14060699", "source_location": "Table 1 and section 3.1",
        "source_evidence": "L13 replaced with 6-aminohexanoic acid; amide resin used",
        "compiled_smiles": cases["C6"]["modified_smiles"],
        "compiled_formula": rdMolDescriptors.CalcMolFormula(c6),
        "compiled_average_mass": round(Descriptors.MolWt(c6), 3),
        "reported_mass": 2847.49,
        "caveat": "Paper reports 2847.49 and [M+3H]3+ m/z 949.83; no author SMILES "
                  "to establish atomwise exact identity. The m/z is consistent with the "
                  "compiled neutral mass after protonation (within rounding).",
    })

    c7 = Chem.MolFromSmiles(cases["C7"]["modified_smiles"])
    results.append({
        "case_id": "C7", "verdict": "proxy_peg_terminal_and_mass_mismatch",
        "source_doi": "10.3390/pharmaceutics15051391",
        "source_location": "Scheme 1b (hydroxyl-terminated PEG), Table 1",
        "source_image": str(output / "sources" / "C7_scheme1_PEG.png"),
        "compiled_smiles": cases["C7"]["modified_smiles"],
        "compiled_formula": rdMolDescriptors.CalcMolFormula(c7),
        "compiled_average_mass": round(Descriptors.MolWt(c7), 3),
        "reported_calculated_mass": 1872.3,
        "mass_difference_reported_minus_compiled": round(1872.3 - Descriptors.MolWt(c7), 3),
        "caveat": "Compiled PEG ends in O-methyl; Scheme 1b depicts HO-PEG. "
                  "The diagram and tabulated mass do not uniquely establish a replacement SMILES; "
                  "do not infer one from mass alone.",
    })

    results.sort(key=lambda item: int(item["case_id"][1:]))
    summary = {"method": "RDKit canonical isomeric SMILES comparison with primary ACS "
                         "author CSVs; MDPI source-figure and Table 1 cross-checks",
               "rdkit_version": Chem.rdBase.rdkitVersion, "cases": results,
               "production_templates_changed": False,
               "evaluator_rerun": False,
               "evaluator_note": "No production structure was replaced during the active "
                                 "42/43/44 search batch; no before/after score is asserted."}
    path = output / "exact_verification.json"
    for item in results:
        if item["case_id"] in AUTHOR_ROWS:
            image = output / "images" / f"{item['case_id']}_author.png"
            Draw.MolToFile(Chem.MolFromSmiles(item["author_smiles"]), str(image), size=(1600, 900))
            item["author_image"] = str(image)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with (output / "exact_structure_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("case_id", "verdict", "source_doi",
            "author_formula", "compiled_formula", "author_average_mass", "compiled_average_mass",
            "exact_isomeric_smiles_match", "full_atom_graph_match_ignoring_chirality_and_hydrogen_site",
            "compiled_smiles", "author_smiles"))
        writer.writeheader()
        writer.writerows({key: item.get(key, "") for key in writer.fieldnames} for item in results)
    (output / "evaluator_impact_exact.json").write_text(json.dumps({
        "status": "not_run", "production_templates_changed": False,
        "reason": "C4 author stereo and C10 histidine proton site differ from active templates; "
                  "C7 has no unambiguous replacement SMILES. Do not mix an offline correction "
                  "with the currently running 42/43/44 batch or invent a score delta."
    }, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    for item in verify()["cases"]:
        print(item["case_id"], item["verdict"])
