"""Versioned, deterministic AMP sequence and operation descriptors."""

from __future__ import annotations

from typing import Any


FEATURE_VERSION = "1.0.0"
RESIDUE_MASS = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886, "C": 103.1388,
    "E": 129.1155, "Q": 128.1307, "G": 57.0519, "H": 137.1411, "I": 113.1594,
    "L": 113.1594, "K": 128.1741, "M": 131.1926, "F": 147.1766, "P": 97.1167,
    "S": 87.0782, "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}
HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "E": -3.5, "Q": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
MASS_DELTAS = {
    "C_TERMINAL_AMIDATION": -0.9840,
    "N_TERMINAL_ACETYLATION": 42.0106,
    "D_AMINO_ACID_SUBSTITUTION": 0.0,
    "DISULFIDE_BOND": -2.0157,
    "HEAD_TO_TAIL_CYCLIZATION": -18.0106,
    "N_METHYLATION": 14.0157,
    "ORNITHINE": -14.0262,
    "D_ORNITHINE": -14.0262,
    "DIAMINOBUTYRIC_ACID": -28.0524,
    "D_DIAMINOBUTYRIC_ACID": -28.0524,
    "DIAMINOPROPIONIC_ACID": -42.0786,
    "NORLEUCINE": -17.9552,
}
LIPID_MASS_DELTAS = {
    "OCTANOYL_C8": 126.1045,
    "DECANOYL_C10": 154.1358,
    "DODECANOYL_C12": 182.1671,
    "TETRADECANOYL_C14": 210.1984,
    "HEXADECANOYL_C16": 238.2297,
}


def sequence_features(sequence: str) -> dict[str, Any]:
    length = len(sequence)
    positive = sequence.count("K") + sequence.count("R") + 0.1 * sequence.count("H") + 1.0
    negative = sequence.count("D") + sequence.count("E") + 1.0
    return {
        "feature_version": FEATURE_VERSION,
        "length": length,
        "estimated_net_charge_ph7": round(positive - negative, 3),
        "molecular_weight_da": round(sum(RESIDUE_MASS[item] for item in sequence) + 18.0153, 3),
        "mean_kyte_doolittle_hydropathy": round(sum(HYDROPATHY[item] for item in sequence) / length, 3),
        "basic_residue_fraction": round(sum(sequence.count(item) for item in "KRH") / length, 4),
        "acidic_residue_fraction": round(sum(sequence.count(item) for item in "DE") / length, 4),
        "aromatic_residue_fraction": round(sum(sequence.count(item) for item in "FWY") / length, 4),
    }


def operation_positions(operation: dict[str, Any]) -> list[int]:
    if "positions" in operation:
        return list(operation["positions"])
    if "position" in operation:
        return [operation["position"]]
    if "cysteine_positions" in operation:
        return list(operation["cysteine_positions"])
    if operation.get("attachment_site", {}).get("kind") == "LYS_SIDECHAIN":
        return [operation["attachment_site"]["position"]]
    if "amine_position" in operation:
        return [operation["amine_position"], operation["carboxyl_position"]]
    return []


def local_windows(sequence: str, operation: dict[str, Any], *, radius: int = 2) -> list[dict[str, Any]]:
    return [
        {
            "position": position,
            "window": sequence[max(0, position - radius - 1) : min(len(sequence), position + radius)],
        }
        for position in operation_positions(operation)
    ]


def calculate_operation_features(sequence: str, operation: dict[str, Any]) -> dict[str, Any]:
    parent = sequence_features(sequence)
    operation_type = operation["type"]
    mass_delta = (
        LIPID_MASS_DELTAS.get(operation.get("lipid_id"))
        if operation_type == "LIPIDATION"
        else MASS_DELTAS.get(operation_type)
    )
    charge_delta = 0.0
    if operation_type == "C_TERMINAL_AMIDATION":
        charge_delta = 1.0
    elif operation_type == "N_TERMINAL_ACETYLATION":
        charge_delta = -1.0
    return {
        "feature_version": FEATURE_VERSION,
        "parent": parent,
        "operation": operation,
        "delta": {
            "sequence_length": 0,
            "estimated_net_charge_ph7": charge_delta,
            "molecular_weight_da": round(mass_delta, 3) if mass_delta is not None else None,
        },
        "local_windows": local_windows(sequence, operation),
        "occupied_resources": {
            "n_terminus": operation_type in {
                "N_TERMINAL_ACETYLATION",
                "HEAD_TO_TAIL_CYCLIZATION",
                "PEGYLATION",
                "GLYCOSYLATION",
                "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION",
                "BRANCHED_LIPIDATION",
            }
            or operation.get("attachment_site", {}).get("kind") == "N_TERMINUS",
            "c_terminus": operation_type in {
                "C_TERMINAL_AMIDATION",
                "HEAD_TO_TAIL_CYCLIZATION",
                "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION",
            },
            "residue_positions": operation_positions(operation),
        },
        "rdkit_descriptors": None,
    }
