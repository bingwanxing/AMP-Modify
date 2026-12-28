"""Deterministic human-readable rendering of normalized operations."""

from __future__ import annotations

from typing import Any


RESIDUE_LABELS = {
    "ORNITHINE": "Orn",
    "D_ORNITHINE": "D-Orn",
    "DIAMINOBUTYRIC_ACID": "Dab",
    "D_DIAMINOBUTYRIC_ACID": "D-Dab",
    "DIAMINOPROPIONIC_ACID": "Dap",
    "NORLEUCINE": "Nle",
}


def render_display_sequence(parent_sequence: str, operation: dict[str, Any]) -> str:
    modification_type = operation["type"]
    if modification_type == "CANONICAL_RESIDUE_SUBSTITUTION":
        residues = list(parent_sequence)
        residues[operation["position"] - 1] = operation["to_residue"]
        return "".join(residues)
    if modification_type == "C_TERMINAL_AMIDATION":
        return f"{parent_sequence}-NH2"
    if modification_type == "N_TERMINAL_ACETYLATION":
        return f"Ac-{parent_sequence}"
    if modification_type == "D_AMINO_ACID_SUBSTITUTION":
        positions = set(operation["positions"])
        residues = [
            f"[D-{residue}{index}]" if index in positions else residue
            for index, residue in enumerate(parent_sequence, start=1)
        ]
        return "".join(residues)
    if modification_type == "LIPIDATION":
        site = operation["attachment_site"]
        lipid_id = operation["lipid_id"]
        if site["kind"] == "N_TERMINUS":
            return f"{lipid_id}@N-{parent_sequence}"
        return f"{parent_sequence}{{{lipid_id}@K{site['position']}}}"
    if modification_type == "DISULFIDE_BOND":
        first, second = operation["cysteine_positions"]
        return f"{parent_sequence}{{SS:C{first}-C{second}}}"
    if modification_type == "HEAD_TO_TAIL_CYCLIZATION":
        return f"cyclo[{parent_sequence}]"
    if modification_type == "LACTAM_BRIDGE":
        amine = operation["amine_position"]
        carboxyl = operation["carboxyl_position"]
        residue = parent_sequence[carboxyl - 1]
        return f"{parent_sequence}{{Lactam:K{amine}-{residue}{carboxyl}}}"
    if modification_type == "N_METHYLATION":
        position = operation["position"]
        residues = list(parent_sequence)
        residues[position - 1] = f"[NMe-{residues[position - 1]}{position}]"
        return "".join(residues)
    if modification_type in RESIDUE_LABELS:
        position = operation["position"]
        residues = list(parent_sequence)
        residues[position - 1] = (
            f"[{RESIDUE_LABELS[modification_type]}-{residues[position - 1]}{position}]"
        )
        return "".join(residues)
    if modification_type == "HYDROCARBON_STAPLE":
        left, right = operation["positions"]
        return f"{parent_sequence}{{Staple:{operation['staple_id']}@{left}-{right}}}"
    if modification_type == "NONCANONICAL_RESIDUE_SUBSTITUTION":
        position = operation["position"]
        residues = list(parent_sequence)
        residues[position - 1] = f"[{operation['residue_id']}@{position}]"
        return "".join(residues)
    if modification_type == "PEGYLATION":
        return f"{operation['peg_id']}@N-{parent_sequence}"
    if modification_type == "GLYCOSYLATION":
        return f"T(GlcNAc)-{parent_sequence}"
    if modification_type == "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION":
        return f"cyclo[Glu(sidechain)-N:{parent_sequence}-E]"
    if modification_type == "BRANCHED_LIPIDATION":
        return f"2x{operation['lipid_id']}@Lys-scaffold-N-{parent_sequence}"
    raise ValueError(f"unsupported operation type: {modification_type}")


def render_combined_display_sequence(
    parent_sequence: str, operations: list[dict[str, Any]]
) -> str:
    """Render all operations as annotations on one peptide representation."""
    residues = list(parent_sequence)
    for operation in operations:
        if operation["type"] == "CANONICAL_RESIDUE_SUBSTITUTION":
            residues[operation["position"] - 1] = operation["to_residue"]
    rendered_sequence = "".join(residues)
    prefix = ""
    suffix = ""
    cyclic = False
    annotations: list[str] = []
    for operation in operations:
        modification_type = operation["type"]
        if modification_type == "CANONICAL_RESIDUE_SUBSTITUTION":
            continue
        elif modification_type == "C_TERMINAL_AMIDATION":
            suffix = "-NH2"
        elif modification_type == "N_TERMINAL_ACETYLATION":
            prefix = "Ac-"
        elif modification_type == "HEAD_TO_TAIL_CYCLIZATION":
            cyclic = True
        elif modification_type == "D_AMINO_ACID_SUBSTITUTION":
            sites = ",".join(
                f"{parent_sequence[position - 1]}{position}"
                for position in operation["positions"]
            )
            annotations.append(f"D-AA:{sites}")
        elif modification_type == "LIPIDATION":
            site = operation["attachment_site"]
            site_label = (
                "N" if site["kind"] == "N_TERMINUS" else f"K{site['position']}"
            )
            annotations.append(f"Lipid:{operation['lipid_id']}@{site_label}")
        elif modification_type == "DISULFIDE_BOND":
            first, second = operation["cysteine_positions"]
            annotations.append(f"SS:C{first}-C{second}")
        elif modification_type == "LACTAM_BRIDGE":
            carboxyl = operation["carboxyl_position"]
            annotations.append(
                f"Lactam:K{operation['amine_position']}-"
                f"{parent_sequence[carboxyl - 1]}{carboxyl}"
            )
        elif modification_type == "N_METHYLATION":
            position = operation["position"]
            annotations.append(f"NMe:{parent_sequence[position - 1]}{position}")
        elif modification_type in RESIDUE_LABELS:
            position = operation["position"]
            annotations.append(
                f"{RESIDUE_LABELS[modification_type]}@"
                f"{parent_sequence[position - 1]}{position}"
            )
        elif modification_type == "HYDROCARBON_STAPLE":
            left, right = operation["positions"]
            annotations.append(f"Staple:{operation['staple_id']}@{left}-{right}")
        elif modification_type == "NONCANONICAL_RESIDUE_SUBSTITUTION":
            position = operation["position"]
            annotations.append(f"{operation['residue_id']}@{parent_sequence[position - 1]}{position}")
        elif modification_type == "PEGYLATION":
            annotations.append(f"PEG:{operation['peg_id']}@N")
        elif modification_type == "GLYCOSYLATION":
            annotations.append(f"Glycan:{operation['glycan_id']}@N-Thr")
        elif modification_type == "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION":
            annotations.append("Cyclization:C-terminal-Glu-sidechain-to-N")
        elif modification_type == "BRANCHED_LIPIDATION":
            annotations.append(f"BranchedLipid:2x{operation['lipid_id']}@N")
        else:
            raise ValueError(f"unsupported operation type: {modification_type}")
    peptide = f"{prefix}{rendered_sequence}{suffix}"
    if cyclic:
        peptide = f"cyclo[{peptide}]"
    if annotations:
        peptide += "{" + ";".join(annotations) + "}"
    return peptide
