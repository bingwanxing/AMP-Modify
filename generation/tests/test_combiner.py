from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from generation.combiner import (
    CombinationValidationError,
    ScreenedCandidateCombiner,
    candidate_id,
    normalize_combination,
    normalize_operations,
    operation_semantic_fingerprint,
)
from generation.validator import GenerationRuleValidator, canonical_json


class ScreenedCandidateCombinerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validator = GenerationRuleValidator()
        cls.combiner = ScreenedCandidateCombiner(cls.validator)

    @staticmethod
    def _candidate(sequence: str, operation: dict) -> dict:
        return {
            "candidate_id": candidate_id(sequence, operation),
            "parent_sequence": sequence,
            "operation": operation,
            "display_sequence": "selected-single",
        }

    def _combine(self, sequence: str, operations: list[dict], **kwargs: object) -> dict:
        document = {
            "candidates": [self._candidate(sequence, operation) for operation in operations]
        }
        with tempfile.TemporaryDirectory() as temporary:
            return self.combiner.combine_document(
                document,
                input_path=Path(temporary) / "screened.json",
                **kwargs,
            )

    def test_terminal_and_specific_chemical_site_conflicts_are_rejected(self) -> None:
        cases = [
            (
                "ACKAAECK",
                {"type": "N_TERMINAL_ACETYLATION"},
                {
                    "type": "LIPIDATION",
                    "attachment_site": {"kind": "N_TERMINUS"},
                    "lipid_id": "OCTANOYL_C8",
                },
                "N_TERMINAL_AMINE",
            ),
            (
                "ACKAAECK",
                {"type": "C_TERMINAL_AMIDATION"},
                {"type": "HEAD_TO_TAIL_CYCLIZATION"},
                "C_TERMINAL_CARBOXYL",
            ),
            (
                "ACACACA",
                {"type": "DISULFIDE_BOND", "cysteine_positions": [2, 4]},
                {"type": "DISULFIDE_BOND", "cysteine_positions": [4, 6]},
                "CYS_THIOL:4",
            ),
            (
                "AKAAE",
                {"type": "ORNITHINE", "position": 2},
                {
                    "type": "LACTAM_BRIDGE",
                    "amine_position": 2,
                    "carboxyl_position": 5,
                },
                "SIDECHAIN_AMINE:2",
            ),
            (
                "AKAAA",
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2]},
                {"type": "D_ORNITHINE", "position": 2},
                "ALPHA_STEREOCENTER:2",
            ),
            (
                "AKAAA",
                {"type": "ORNITHINE", "position": 2},
                {"type": "D_ORNITHINE", "position": 2},
                "SIDECHAIN_IDENTITY:2",
            ),
        ]
        for sequence, first, second, site in cases:
            with self.subTest(first=first["type"], second=second["type"]):
                with self.assertRaises(CombinationValidationError) as caught:
                    normalize_combination(self.validator, sequence, [first, second])
                self.assertEqual(caught.exception.code, "CHEMICAL_SITE_CONFLICT")
                self.assertEqual(caught.exception.site, site)

    def test_same_residue_compatible_chemical_sites_are_allowed(self) -> None:
        cases = [
            (
                "ACAAA",
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2]},
                {"type": "N_METHYLATION", "position": 2},
            ),
            (
                "ACACA",
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2]},
                {"type": "DISULFIDE_BOND", "cysteine_positions": [2, 4]},
            ),
            (
                "AKAAA",
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2]},
                {
                    "type": "LIPIDATION",
                    "attachment_site": {"kind": "LYS_SIDECHAIN", "position": 2},
                    "lipid_id": "OCTANOYL_C8",
                },
            ),
            (
                "AKAAE",
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2]},
                {
                    "type": "LACTAM_BRIDGE",
                    "amine_position": 2,
                    "carboxyl_position": 5,
                },
            ),
        ]
        for sequence, first, second in cases:
            with self.subTest(second=second["type"]):
                self.assertEqual(
                    len(normalize_combination(self.validator, sequence, [first, second])),
                    2,
                )

    def test_repeated_type_limits_and_operation_permutations(self) -> None:
        sequence = "AKKAA"
        operations = [
            {"type": "N_METHYLATION", "position": 3},
            {"type": "N_METHYLATION", "position": 2},
            {"type": "C_TERMINAL_AMIDATION"},
        ]
        normalized = normalize_operations(self.validator, sequence, operations)
        self.assertEqual(normalized, normalize_operations(self.validator, sequence, operations[::-1]))
        self.assertEqual(
            candidate_id(sequence, normalized),
            candidate_id(sequence, normalize_operations(self.validator, sequence, operations[::-1])),
        )
        with self.assertRaises(CombinationValidationError) as caught:
            normalize_operations(
                self.validator,
                sequence,
                [
                    {"type": "C_TERMINAL_AMIDATION"},
                    {"type": "C_TERMINAL_AMIDATION"},
                ],
            )
        self.assertEqual(
            caught.exception.code, "MODIFICATION_INSTANCE_LIMIT_EXCEEDED"
        )

    def test_second_third_and_fourth_layers_expand_independently(self) -> None:
        sequence = "AKKMA"
        singles = [
            self._candidate(sequence, {"type": "C_TERMINAL_AMIDATION"}),
            self._candidate(sequence, {"type": "N_METHYLATION", "position": 2}),
            self._candidate(sequence, {"type": "N_METHYLATION", "position": 3}),
            self._candidate(sequence, {"type": "NORLEUCINE", "position": 4}),
        ]
        document = {"candidates": singles}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pairs = self.combiner.combine_document(
                document,
                input_path=root / "singles.json",
            )
            triples = self.combiner.extend_document(
                {"candidates": pairs["candidates"]},
                document,
                input_path=root / "pairs.json",
                singles_path=root / "singles.json",
                target_operation_count=3,
            )
            quads = self.combiner.extend_document(
                {"candidates": triples["candidates"]},
                document,
                input_path=root / "triples.json",
                singles_path=root / "singles.json",
                target_operation_count=4,
            )
        self.assertTrue(pairs["candidates"])
        self.assertTrue(triples["candidates"])
        self.assertTrue(quads["candidates"])
        self.assertTrue(all(item["operation_count"] == 4 for item in quads["candidates"]))
        self.assertIn("{", quads["candidates"][0]["display_sequence"])
        self.assertNotIn(" + ", quads["candidates"][0]["display_sequence"])

    def test_seed_depth_must_match_requested_single_level_extension(self) -> None:
        sequence = "AKKAA"
        pairs = self._combine(
            sequence,
            [
                {"type": "C_TERMINAL_AMIDATION"},
                {"type": "N_METHYLATION", "position": 2},
            ],
        )
        singles = {
            "candidates": [
                self._candidate(sequence, {"type": "N_METHYLATION", "position": 3})
            ]
        }
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "target_operation_count - 1"):
                self.combiner.extend_document(
                    {"candidates": pairs["candidates"]},
                    singles,
                    input_path=Path(temporary) / "pairs.json",
                    singles_path=Path(temporary) / "singles.json",
                    target_operation_count=4,
                )

    def test_parent_limit_and_structured_rejection_statistics(self) -> None:
        result = self._combine(
            "AKKAA",
            [
                {"type": "C_TERMINAL_AMIDATION"},
                {"type": "N_TERMINAL_ACETYLATION"},
                {"type": "N_METHYLATION", "position": 2},
                {"type": "N_METHYLATION", "position": 3},
            ],
            max_combinations_per_parent=1,
        )
        self.assertEqual(result["status"], "LIMIT_REACHED")
        self.assertEqual(result["summary"]["generated_count"], 1)
        self.assertEqual(result["summary"]["truncated_parent_count"], 1)
        self.assertIsInstance(result["summary"]["rejection_counts"], dict)

    def test_d_amino_acid_grouping_has_one_semantic_fingerprint(self) -> None:
        sequence = "AKLMA"
        first = normalize_operations(
            self.validator,
            sequence,
            [
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2]},
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [3, 4]},
            ],
        )
        second = normalize_operations(
            self.validator,
            sequence,
            [
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2, 3]},
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [4]},
            ],
        )
        self.assertNotEqual(canonical_json(first), canonical_json(second))
        self.assertEqual(
            operation_semantic_fingerprint(first),
            operation_semantic_fingerprint(second),
        )

    def test_d_amino_acid_grouping_is_deduplicated_in_real_expansion(self) -> None:
        result = self._combine(
            "AKLMA",
            [
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2]},
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [3, 4]},
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2, 3]},
                {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [4]},
            ],
        )
        fingerprints = [
            operation_semantic_fingerprint(candidate["operations"])
            for candidate in result["candidates"]
        ]
        self.assertEqual(len(fingerprints), len(set(fingerprints)))
        self.assertEqual(result["summary"]["rejection_counts"]["SEMANTIC_DUPLICATE"], 1)

    def test_input_order_does_not_change_candidates_or_search_summary(self) -> None:
        sequence = "AKKMA"
        operations = [
            {"type": "C_TERMINAL_AMIDATION"},
            {"type": "N_TERMINAL_ACETYLATION"},
            {"type": "N_METHYLATION", "position": 2},
            {"type": "N_METHYLATION", "position": 3},
            {"type": "NORLEUCINE", "position": 4},
        ]
        forward = self._combine(sequence, operations, max_combinations_per_parent=4)
        reverse = self._combine(
            sequence, operations[::-1], max_combinations_per_parent=4
        )
        self.assertEqual(forward["summary"], reverse["summary"])
        self.assertEqual(forward["candidates"], reverse["candidates"])

    def test_operation_hard_cap_is_enforced(self) -> None:
        with self.assertRaises(CombinationValidationError) as caught:
            normalize_operations(
                self.validator,
                "AKKKKKKKKKA",
                [
                    {"type": "N_METHYLATION", "position": position}
                    for position in range(2, 11)
                ],
            )
        self.assertEqual(
            caught.exception.code, "COMBINATION_OPERATION_COUNT_INVALID"
        )

    def test_legacy_pair_candidate_id_is_unchanged(self) -> None:
        sequence = "AKAAA"
        operations = [
            {"type": "C_TERMINAL_AMIDATION"},
            {"type": "N_METHYLATION", "position": 2},
        ]
        legacy_id = hashlib.sha256(
            f"{sequence}\n{canonical_json(operations)}".encode("ascii")
        ).hexdigest()
        result = self._combine(sequence, operations)
        self.assertEqual(result["candidates"][0]["candidate_id"], legacy_id)

    def test_combiner_rejects_precombined_single_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "not a single-modification"):
                self.combiner.combine_document(
                    {"candidates": [{"operations": []}]},
                    input_path=Path(temporary) / "invalid.json",
                )


if __name__ == "__main__":
    unittest.main()
