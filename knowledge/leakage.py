"""Connected-component sequence embargo for knowledge split isolation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from knowledge.similarity import AlignmentResult, global_alignment


def clustered_leakage_matches(
    training_sequences: set[str], heldout_sequences: set[str]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int], dict[str, int]]:
    """Embargo every train sequence in a >=0.80 near-duplicate held-out component."""

    sequences = sorted(training_sequences | heldout_sequences)
    parent = {sequence: sequence for sequence in sequences}
    alignments: dict[tuple[str, str], AlignmentResult] = {}

    def find(sequence: str) -> str:
        while parent[sequence] != sequence:
            parent[sequence] = parent[parent[sequence]]
            sequence = parent[sequence]
        return sequence

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            first, second = sorted((left_root, right_root))
            parent[second] = first

    def alignment(left: str, right: str) -> AlignmentResult:
        key = tuple(sorted((left, right)))
        if key not in alignments:
            alignments[key] = global_alignment(*key)
        return alignments[key]

    # Build the graph across all sequences, not only cross-split pairs. This is
    # what makes the embargo transitive through a shared train/train scaffold.
    for index, left in enumerate(sequences):
        for right in sequences[index + 1 :]:
            length_ratio = min(len(left), len(right)) / max(len(left), len(right))
            if length_ratio < 0.8:
                continue
            result = alignment(left, right)
            if result.identity >= 0.8 and result.coverage >= 0.8:
                union(left, right)

    components: dict[str, set[str]] = defaultdict(set)
    for sequence in sequences:
        components[find(sequence)].add(sequence)

    sensitivity = {"0.70": 0, "0.80": 0, "0.90": 0}
    direct_matches: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for training in sorted(training_sequences):
        for heldout in sorted(heldout_sequences):
            length_ratio = min(len(training), len(heldout)) / max(len(training), len(heldout))
            if length_ratio < 0.7:
                continue
            if training == heldout:
                identity = coverage = 1.0
            else:
                result = alignment(training, heldout)
                identity, coverage = result.identity, result.coverage
            for threshold in (0.7, 0.8, 0.9):
                if identity >= threshold and coverage >= threshold:
                    sensitivity[f"{threshold:.2f}"] += 1
            if identity >= 0.8 and coverage >= 0.8:
                direct_matches[training].append(
                    {
                        "heldout_sequence": heldout,
                        "identity": round(identity, 6),
                        "coverage": round(coverage, 6),
                        "kind": "EXACT_PARENT" if training == heldout else "NEAR_DUPLICATE_PARENT",
                    }
                )

    matches: dict[str, list[dict[str, Any]]] = {}
    for training in sorted(training_sequences):
        heldout_component = sorted(components[find(training)] & heldout_sequences)
        if not heldout_component:
            continue
        if direct_matches.get(training):
            matches[training] = direct_matches[training]
            continue
        best_heldout = max(
            heldout_component,
            key=lambda sequence: (
                alignment(training, sequence).identity * alignment(training, sequence).coverage,
                sequence,
            ),
        )
        result = alignment(training, best_heldout)
        matches[training] = [
            {
                "heldout_sequence": best_heldout,
                "identity": round(result.identity, 6),
                "coverage": round(result.coverage, 6),
                "kind": "NEAR_DUPLICATE_CLUSTER_TRANSITIVE",
            }
        ]
    mixed_components = [
        members
        for members in components.values()
        if members & training_sequences and members & heldout_sequences
    ]
    cluster_stats = {
        "total_component_count": len(components),
        "multi_sequence_component_count": sum(len(members) > 1 for members in components.values()),
        "mixed_split_component_count": len(mixed_components),
        "largest_component_size": max((len(members) for members in components.values()), default=0),
        "direct_embargoed_training_sequence_count": sum(
            bool(direct_matches.get(sequence)) for sequence in matches
        ),
        "transitive_embargoed_training_sequence_count": sum(
            not direct_matches.get(sequence) for sequence in matches
        ),
    }
    return matches, sensitivity, cluster_stats
