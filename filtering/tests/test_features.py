from __future__ import annotations

import math
import unittest

import numpy as np

from filtering.features import Event, build_event_features, build_event_features_from_events, event_matrix_from_metadata
from filtering.rotary import RotaryPositionalEmbeddings


class EventFeatureTests(unittest.TestCase):
    def test_all_generation_operation_types_map_to_events(self) -> None:
        sequence = "ACKMAECK"
        operations = [
            {"type": "C_TERMINAL_AMIDATION"},
            {"type": "N_TERMINAL_ACETYLATION"},
            {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2, 4]},
            {
                "type": "LIPIDATION",
                "attachment_site": {"kind": "LYS_SIDECHAIN", "position": 3},
                "lipid_id": "DODECANOYL_C12",
            },
            {"type": "DISULFIDE_BOND", "cysteine_positions": [2, 7]},
            {"type": "HEAD_TO_TAIL_CYCLIZATION"},
            {"type": "LACTAM_BRIDGE", "amine_position": 3, "carboxyl_position": 6},
            {"type": "N_METHYLATION", "position": 4},
            {"type": "ORNITHINE", "position": 3},
            {"type": "D_ORNITHINE", "position": 3},
            {"type": "DIAMINOBUTYRIC_ACID", "position": 3},
            {"type": "D_DIAMINOBUTYRIC_ACID", "position": 3},
            {"type": "DIAMINOPROPIONIC_ACID", "position": 3},
            {"type": "NORLEUCINE", "position": 4},
            {"type": "HYDROCARBON_STAPLE", "positions": [1, 5], "staple_id": "S5_I_I4"},
            {"type": "NONCANONICAL_RESIDUE_SUBSTITUTION", "position": 4, "residue_id": "AHX"},
            {
                "type": "PEGYLATION",
                "attachment_site": {"kind": "N_TERMINUS"},
                "peg_id": "MPEG6_ACETYL",
            },
            {"type": "GLYCOSYLATION", "glycan_id": "N_TERMINAL_THR_O_GLCNAC"},
            {
                "type": "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION",
                "template_id": "C_TERMINAL_GLU_SIDECHAIN_TO_N_TERMINUS",
            },
            {
                "type": "BRANCHED_LIPIDATION",
                "attachment_site": {"kind": "N_TERMINUS"},
                "scaffold_id": "LYS_BIS_ACYL",
                "lipid_id": "OCTANOYL_C8",
            },
        ]
        for operation in operations:
            with self.subTest(operation=operation["type"]):
                row = build_event_features(sequence, [operation])
                expected = 2 if operation["type"] == "D_AMINO_ACID_SUBSTITUTION" else 1
                self.assertEqual(row["event_total_count"], expected)
                self.assertNotEqual(row["event_scope"], "unmodified")

    def test_event_matrix_preserves_training_missing_value_policy(self) -> None:
        row = {
            "count": 3,
            "nullable": math.nan,
            "event_scope": "unmodified",
        }
        metadata = {
            "numeric_columns": ["count", "nullable"],
            "numeric_means": {"count": 1.0, "nullable": 2.0},
            "numeric_stds": {"count": 2.0, "nullable": 4.0},
            "missing_flag_columns": ["nullable"],
            "categorical_columns": ["event_scope"],
            "category_levels": {
                "event_scope": ["unmodified", "__missing__", "__other__"]
            },
        }
        matrix = event_matrix_from_metadata([row], metadata)
        np.testing.assert_allclose(matrix[0], [1.0, -0.5, 1.0, 1.0, 0.0, 0.0])

    def test_custom_event_uses_macro_features_without_claiming_a_selected_subtype(self) -> None:
        row = build_event_features_from_events(
            "ACKMAECK",
            [
                Event(
                    name="CUSTOM_BETA_TURN_STAPLE",
                    macro="PENDANT_GROUP",
                    position=3,
                    changes=("mass", "charge"),
                    confidence="low",
                    requires_manual_review=True,
                )
            ],
        )
        self.assertEqual(row["event_total_count"], 1)
        self.assertEqual(row["event_low_confidence_count"], 1)
        self.assertEqual(row["event_manual_review_count"], 1)
        self.assertEqual(row["pendant_group_event_count"], 1)
        self.assertEqual(row["lipidation_event_count"], 0)
        self.assertEqual(row["changes_mass_event_count"], 1)
        self.assertEqual(row["changes_charge_event_count"], 1)

    def test_unknown_event_preserves_an_explicit_unresolved_state(self) -> None:
        row = build_event_features_from_events(
            "ACKMAECK",
            [
                Event(
                    name="CUSTOM_FUTURE_CHEMISTRY",
                    macro="UNKNOWN_OR_UNRESOLVED",
                    position=None,
                    confidence="low",
                    requires_manual_review=True,
                )
            ],
        )
        self.assertEqual(row["unknown_or_unresolved_event_count"], 1)
        self.assertEqual(row["event_scope"], "unresolved_only")

    def test_rotary_compat_keeps_position_zero_unchanged(self) -> None:
        import torch

        rotary = RotaryPositionalEmbeddings(dim=4, max_seq_len=2)
        values = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
        torch.testing.assert_close(rotary(values), values)


if __name__ == "__main__":
    unittest.main()
