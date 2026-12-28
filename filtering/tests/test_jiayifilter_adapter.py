from __future__ import annotations

import unittest

from filtering.jiayifilter_adapter import (
    CandidateAdaptationError,
    adapt_event_backed_candidate,
)
from smiles.compiler import CandidateStructureCompiler


class JiayifilterAdapterTests(unittest.TestCase):
    parent_sequence = "ACKMAECK"

    def _parent_smiles(self) -> str:
        return CandidateStructureCompiler().compile_parent(self.parent_sequence).isomeric_smiles

    def test_custom_event_becomes_a_fixed_feature_row(self) -> None:
        adapted = adapt_event_backed_candidate(
            {
                "display_sequence": "ACKMAECK-[custom]",
                "isomeric_smiles": self._parent_smiles(),
                "modification_event": {
                    "macro_category": "PENDANT_GROUP",
                    "normalized_name": "CUSTOM_AZA_MACROCYCLE",
                    "subtype_status": "CUSTOM",
                    "changes": {"mass": True, "charge": True},
                    "positions": [3],
                    "custom_spec": {
                        "kind": "EXTERNAL_STRUCTURE",
                        "description": "The complete modified peptide is supplied as isomeric SMILES.",
                    },
                },
            },
            self.parent_sequence,
        )
        candidate = adapted.candidate
        self.assertEqual(len(candidate["candidate_id"]), 64)
        self.assertEqual(candidate["input_adapter"]["mode"], "EVENT_BACKED_CUSTOM")
        self.assertEqual(candidate["modification_events"][0]["macro_category"], "PENDANT_GROUP")
        self.assertEqual(adapted.event_features["pendant_group_event_count"], 1)
        self.assertEqual(adapted.event_features["lipidation_event_count"], 0)
        self.assertEqual(adapted.event_features["event_low_confidence_count"], 1)
        self.assertEqual(adapted.event_features["event_manual_review_count"], 1)

    def test_unknown_macro_is_explicitly_mapped_to_unresolved(self) -> None:
        adapted = adapt_event_backed_candidate(
            {
                "isomeric_smiles": self._parent_smiles(),
                "modification_events": [
                    {
                        "macro_category": "FUTURE_SUPRAMOLECULAR",
                        "normalized_name": "CUSTOM_FUTURE_GROUP",
                        "subtype_status": "CUSTOM",
                        "custom_spec": {"kind": "EXTERNAL_STRUCTURE", "description": "external"},
                    }
                ],
            },
            self.parent_sequence,
        )
        self.assertEqual(
            adapted.candidate["modification_events"][0]["macro_category"],
            "UNKNOWN_OR_UNRESOLVED",
        )
        self.assertEqual(adapted.event_features["event_scope"], "unresolved_only")
        self.assertTrue(adapted.candidate["input_adapter"]["warnings"])

    def test_missing_full_smiles_is_rejected(self) -> None:
        with self.assertRaisesRegex(CandidateAdaptationError, "full modified-peptide") as context:
            adapt_event_backed_candidate(
                {
                    "modification_event": {
                        "macro_category": "PENDANT_GROUP",
                        "subtype_status": "CUSTOM",
                        "custom_spec": {"kind": "EXTERNAL_STRUCTURE", "description": "external"},
                    }
                },
                self.parent_sequence,
            )
        self.assertEqual(context.exception.code, "MISSING_ISOMERIC_SMILES")

    def test_unselected_name_cannot_bypass_the_custom_spec_contract(self) -> None:
        with self.assertRaisesRegex(CandidateAdaptationError, "custom_spec") as context:
            adapt_event_backed_candidate(
                {
                    "isomeric_smiles": self._parent_smiles(),
                    "modification_event": {
                        "macro_category": "PENDANT_GROUP",
                        "normalized_name": "CUSTOM_UNREVIEWED_GROUP",
                        "subtype_status": "SELECTED",
                    },
                },
                self.parent_sequence,
            )
        self.assertEqual(context.exception.code, "MISSING_CUSTOM_SPEC")
