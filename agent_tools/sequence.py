"""Deterministic sequence-level AMP descriptors used by the agent tool layer."""

from __future__ import annotations

import math
import re
from typing import Any

from knowledge.features import HYDROPATHY, sequence_features


_SEQUENCE_PATTERN = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{5,100}$")
_RESIDUES = tuple("ACDEFGHIKLMNPQRSTVWY")
_PKA = {
    "n_terminus": 9.69,
    "c_terminus": 2.34,
    "C": 8.33,
    "D": 3.86,
    "E": 4.25,
    "H": 6.04,
    "K": 10.50,
    "R": 12.40,
    "Y": 10.07,
}


def _net_charge_at_ph(sequence: str, ph: float) -> float:
    positive = 1.0 / (1.0 + 10 ** (ph - _PKA["n_terminus"]))
    negative = 1.0 / (1.0 + 10 ** (_PKA["c_terminus"] - ph))
    for residue in "KRH":
        positive += sequence.count(residue) / (1.0 + 10 ** (ph - _PKA[residue]))
    for residue in "CDEY":
        negative += sequence.count(residue) / (1.0 + 10 ** (_PKA[residue] - ph))
    return positive - negative


def _estimated_pi(sequence: str) -> float:
    lower, upper = 0.0, 14.0
    for _ in range(60):
        midpoint = (lower + upper) / 2
        if _net_charge_at_ph(sequence, midpoint) > 0:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2


def _hydrophobic_moment(sequence: str, *, angle_degrees: float = 100.0) -> float:
    """Return the Kyte-Doolittle alpha-helix hydrophobic moment."""
    angle = math.radians(angle_degrees)
    x = sum(HYDROPATHY[residue] * math.cos(index * angle) for index, residue in enumerate(sequence))
    y = sum(HYDROPATHY[residue] * math.sin(index * angle) for index, residue in enumerate(sequence))
    return math.hypot(x, y) / len(sequence)


def analyze_sequence(sequence: str) -> dict[str, Any]:
    """Validate a standard linear AMP and calculate transparent deterministic descriptors."""
    normalized = sequence.strip()
    if not _SEQUENCE_PATTERN.fullmatch(normalized):
        raise ValueError("sequence must contain 5-100 uppercase standard amino-acid residues")

    composition = {
        residue: round(normalized.count(residue) / len(normalized), 4)
        for residue in _RESIDUES
    }
    hydrophobic_fraction = sum(normalized.count(residue) for residue in "AVILMFWYC") / len(normalized)
    return {
        "status": "SUCCESS",
        "sequence": normalized,
        "descriptors": {
            **sequence_features(normalized),
            "estimated_isoelectric_point": round(_estimated_pi(normalized), 3),
            "estimated_net_charge_ph7_henderson_hasselbalch": round(
                _net_charge_at_ph(normalized, 7.0), 3
            ),
            "hydrophobic_moment_alpha_helix_100_degrees": round(
                _hydrophobic_moment(normalized), 3
            ),
            "hydrophobic_residue_fraction": round(hydrophobic_fraction, 4),
            "amino_acid_composition": composition,
        },
        "assumptions": {
            "topology": "LINEAR",
            "n_terminus": "FREE",
            "c_terminus": "FREE",
            "ionization_model": "Henderson-Hasselbalch with fixed aqueous pKa values",
            "hydrophobic_moment_model": "Kyte-Doolittle, 100-degree alpha-helix periodicity",
        },
    }
