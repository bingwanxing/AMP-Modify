from __future__ import annotations

import unittest

from generation.combiner import candidate_id
from generation.modification_events import modification_event_from_operation
from filtering.service import _guidance, _modification_group, prepare_document
from smiles.compiler import CandidateStructureCompiler


class ServiceTests(unittest.TestCase):
    def test_prepare_document_compiles_generation_output_on_demand(self) -> None:
        operation = {"type": "C_TERMINAL_AMIDATION"}
        document = {
            "parent_sequence": "ACKMAECK",
            "candidates": [
                {
                    "candidate_id": candidate_id("ACKMAECK", operation),
                    "display_sequence": "ACKMAECK-NH2",
                    "operation": operation,
                }
            ]
        }
        batch = prepare_document(document)
        self.assertEqual(batch.candidates[0]["structure_status"], "SUCCESS")
        self.assertTrue(batch.candidates[0]["isomeric_smiles"])
        self.assertEqual(len(batch.candidates[0]["structure_key"]), 64)

    def test_executable_custom_taxonomy_event_still_uses_operation_compiler(self) -> None:
        sequence = "ATAAA"
        operation = {
            "type": "HYDROCARBON_STAPLE",
            "positions": [1, 5],
            "staple_id": "S5_I_I4",
        }
        document = {
            "parent_sequence": sequence,
            "candidates": [
                {
                    "candidate_id": candidate_id(sequence, operation),
                    "display_sequence": "staple[S5_I_I4:T1-A5]",
                    "operation": operation,
                    "modification_event": modification_event_from_operation(operation),
                }
            ],
        }
        batch = prepare_document(document)
        self.assertEqual(batch.candidates[0]["structure_status"], "SUCCESS")
        self.assertEqual(
            batch.entities[1].event_features["topology_event_count"],
            1,
        )

    def test_prepare_document_deduplicates_parent_entities(self) -> None:
        amidation = {"type": "C_TERMINAL_AMIDATION"}
        acetylation = {"type": "N_TERMINAL_ACETYLATION"}
        compiler = CandidateStructureCompiler()
        amidated = compiler.compile_operation("ACKMAECK", amidation)
        acetylated = compiler.compile_operation("ACKMAECK", acetylation)
        document = {
            "candidates": [
                {
                    "candidate_id": candidate_id("ACKMAECK", amidation),
                    "parent_sequence": "ACKMAECK",
                    "display_sequence": "ACKMAECK-NH2",
                    "operation": amidation,
                    "isomeric_smiles": amidated.isomeric_smiles,
                    "structure_key": amidated.structure_key,
                    "structure_status": "SUCCESS",
                },
                {
                    "candidate_id": candidate_id("ACKMAECK", acetylation),
                    "parent_sequence": "ACKMAECK",
                    "display_sequence": "Ac-ACKMAECK",
                    "operation": acetylation,
                    "isomeric_smiles": acetylated.isomeric_smiles,
                    "structure_key": acetylated.structure_key,
                    "structure_status": "SUCCESS",
                },
            ]
        }
        batch = prepare_document(document)
        self.assertEqual(len(batch.candidates), 2)
        self.assertEqual(len(batch.entities), 3)
        self.assertEqual(batch.parent_indices.tolist(), [0, 0])

    def test_prepare_document_accepts_custom_event_backed_candidate(self) -> None:
        parent = "ACKMAECK"
        document = {
            "parent_sequence": parent,
            "candidates": [
                {
                    "display_sequence": "ACKMAECK-[custom]",
                    "isomeric_smiles": CandidateStructureCompiler().compile_parent(parent).isomeric_smiles,
                    "modification_event": {
                        "macro_category": "PENDANT_GROUP",
                        "normalized_name": "CUSTOM_TEST_GROUP",
                        "subtype_status": "CUSTOM",
                        "changes": ["mass"],
                        "positions": [3],
                        "custom_spec": {
                            "kind": "EXTERNAL_STRUCTURE",
                            "description": "Test-only external full structure.",
                        },
                    },
                }
            ],
        }
        batch = prepare_document(document)
        self.assertEqual(len(batch.candidates), 1)
        self.assertEqual(batch.candidates[0]["input_adapter"]["mode"], "EVENT_BACKED_CUSTOM")
        self.assertEqual(batch.entities[1].event_features["pendant_group_event_count"], 1)

    def test_parent_context_is_the_screening_baseline_and_is_bound_to_candidate_id(self) -> None:
        sequence = "ACKMAECK"
        compiler = CandidateStructureCompiler()
        inherited = {"type": "C_TERMINAL_AMIDATION"}
        parent = compiler.compile_operation(sequence, inherited)
        delta = {
            "type": "LIPIDATION",
            "attachment_site": {"kind": "N_TERMINUS"},
            "lipid_id": "OCTANOYL_C8",
        }
        parent_context = {
            "isomeric_smiles": parent.isomeric_smiles,
            "modification_events": [
                {
                    "normalized_name": "C_TERMINAL_AMIDATION",
                    "macro_category": "TERMINAL_MODIFICATION",
                    "subtype_status": "SELECTED",
                    "position_scope": "C_TERMINUS",
                }
            ],
            "reconstruction_operations": [inherited],
        }
        document = {
            "parent_sequence": sequence,
            "parent_chemical_context": parent_context,
            "candidates": [
                {
                    "candidate_id": candidate_id(
                        sequence,
                        delta,
                        parent_structure_key=parent.structure_key,
                    ),
                    "display_sequence": "C8@N-ACKMAECK-NH2",
                    "operation": delta,
                }
            ],
        }
        batch = prepare_document(document)
        self.assertEqual(batch.entities[0].isomeric_smiles, parent.isomeric_smiles)
        self.assertEqual(batch.entities[0].event_features["c_terminal_amidation_event_count"], 1)
        self.assertEqual(batch.entities[1].event_features["c_terminal_amidation_event_count"], 1)
        self.assertEqual(batch.entities[1].event_features["lipidation_event_count"], 1)

    def test_guidance_never_claims_strong_without_reliability_map(self) -> None:
        result = _guidance(
            activity_rank=1,
            candidate_count=20,
            raw_delta=-1.5,
            pair_direction="improve",
            pair_confidence=0.9,
            direction_agreement=1.0,
            signal_agreement=True,
            near_threshold=False,
            safety_warning=False,
            high_risk_group=False,
        )
        self.assertEqual(result["label"], "likely_improvement")
        self.assertIn("reliability map", result["abstain_reason"])

    def test_new_capability_families_use_conservative_guidance(self) -> None:
        operations = [
            {"type": "HYDROCARBON_STAPLE"},
            {"type": "NONCANONICAL_RESIDUE_SUBSTITUTION"},
            {"type": "PEGYLATION"},
            {"type": "GLYCOSYLATION"},
            {"type": "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION"},
            {"type": "BRANCHED_LIPIDATION"},
        ]
        for operation in operations:
            with self.subTest(modification_type=operation["type"]):
                group, high_risk = _modification_group({"operation": operation})
                self.assertEqual(group, operation["type"])
                self.assertTrue(high_risk)

    def test_safety_warning_flags_candidate(self) -> None:
        result = _guidance(
            activity_rank=1,
            candidate_count=20,
            raw_delta=-1.5,
            pair_direction="improve",
            pair_confidence=0.9,
            direction_agreement=1.0,
            signal_agreement=True,
            near_threshold=False,
            safety_warning=True,
            high_risk_group=False,
        )
        self.assertEqual(result["label"], "flagged")


if __name__ == "__main__":
    unittest.main()
