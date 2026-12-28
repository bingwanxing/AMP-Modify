from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from rdkit import Chem

from generation.combiner import candidate_id, normalize_operations
from generation.validator import GenerationRuleValidator
from generation.validator import canonical_json
from smiles.compiler import CandidateStructureCompiler, StructureCompilationError


class CandidateStructureCompilerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.compiler = CandidateStructureCompiler()

    @staticmethod
    def _candidate(sequence: str, operation: dict) -> dict:
        candidate_id = hashlib.sha256(
            f"{sequence}\n{canonical_json(operation)}".encode("ascii")
        ).hexdigest()
        return {
            "candidate_id": candidate_id,
            "parent_sequence": sequence,
            "operation": operation,
            "display_sequence": "test-display",
        }

    @staticmethod
    def _combined_candidate(sequence: str, operations: list[dict]) -> dict:
        candidate_id = hashlib.sha256(
            f"{sequence}\n{canonical_json(operations)}".encode("ascii")
        ).hexdigest()
        return {
            "candidate_id": candidate_id,
            "parent_sequence": sequence,
            "operations": operations,
            "source_candidate_ids": [f"{index:064x}" for index in range(1, len(operations) + 1)],
            "display_sequence": "test-combined-display",
        }

    def test_all_twenty_modification_types_compile_and_round_trip(self) -> None:
        cases = [
            ("ACDEF", {"type": "C_TERMINAL_AMIDATION"}),
            ("ACDEF", {"type": "N_TERMINAL_ACETYLATION"}),
            ("AITAA", {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2, 3]}),
            (
                "AKAAA",
                {
                    "type": "LIPIDATION",
                    "attachment_site": {"kind": "N_TERMINUS"},
                    "lipid_id": "DODECANOYL_C12",
                },
            ),
            ("ACACA", {"type": "DISULFIDE_BOND", "cysteine_positions": [2, 4]}),
            ("ACDEF", {"type": "HEAD_TO_TAIL_CYCLIZATION"}),
            (
                "AKAAE",
                {
                    "type": "LACTAM_BRIDGE",
                    "amine_position": 2,
                    "carboxyl_position": 5,
                },
            ),
            ("AKAAA", {"type": "N_METHYLATION", "position": 2}),
            ("AKAAA", {"type": "ORNITHINE", "position": 2}),
            ("AKAAA", {"type": "D_ORNITHINE", "position": 2}),
            ("AKAAA", {"type": "DIAMINOBUTYRIC_ACID", "position": 2}),
            ("AKAAA", {"type": "D_DIAMINOBUTYRIC_ACID", "position": 2}),
            ("AKAAA", {"type": "DIAMINOPROPIONIC_ACID", "position": 2}),
            ("AMAAA", {"type": "NORLEUCINE", "position": 2}),
            (
                "ATAAA",
                {
                    "type": "HYDROCARBON_STAPLE",
                    "positions": [1, 5],
                    "staple_id": "S5_I_I4",
                },
            ),
            (
                "ALAAA",
                {
                    "type": "NONCANONICAL_RESIDUE_SUBSTITUTION",
                    "position": 2,
                    "residue_id": "AHX",
                },
            ),
            (
                "AAAAA",
                {
                    "type": "PEGYLATION",
                    "attachment_site": {"kind": "N_TERMINUS"},
                    "peg_id": "MPEG6_ACETYL",
                },
            ),
            (
                "AAAAA",
                {
                    "type": "GLYCOSYLATION",
                    "glycan_id": "N_TERMINAL_THR_O_GLCNAC",
                },
            ),
            (
                "AAAAA",
                {
                    "type": "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION",
                    "template_id": "C_TERMINAL_GLU_SIDECHAIN_TO_N_TERMINUS",
                },
            ),
            (
                "AAAAA",
                {
                    "type": "BRANCHED_LIPIDATION",
                    "attachment_site": {"kind": "N_TERMINUS"},
                    "scaffold_id": "LYS_BIS_ACYL",
                    "lipid_id": "OCTANOYL_C8",
                },
            ),
        ]
        for sequence, operation in cases:
            with self.subTest(modification_type=operation["type"]):
                result = self.compiler.compile_operation(sequence, operation)
                molecule = Chem.MolFromSmiles(result.isomeric_smiles)
                self.assertIsNotNone(molecule)
                self.assertEqual(len(Chem.GetMolFrags(molecule)), 1)
                self.assertEqual(len(result.structure_key), 64)

    def test_parent_compilation_uses_the_same_round_trip_policy(self) -> None:
        result = self.compiler.compile_parent("ACKMAECK")
        self.assertIsNotNone(Chem.MolFromSmiles(result.isomeric_smiles))
        self.assertEqual(len(result.structure_key), 64)

    def test_reconstructible_parent_context_preserves_inherited_amidation(self) -> None:
        sequence = "GIGAVLKVLTTGLPALISWIKRKRQQ"
        inherited = [{"type": "C_TERMINAL_AMIDATION"}]
        parent = self.compiler.compile_operations(sequence, inherited)
        context = {
            "isomeric_smiles": parent.isomeric_smiles,
            "modification_events": [{"normalized_name": "C_TERMINAL_AMIDATION"}],
            "reconstruction_operations": inherited,
        }
        modified = self.compiler.compile_with_parent_context(
            sequence,
            [{
                "type": "LIPIDATION",
                "attachment_site": {"kind": "N_TERMINUS"},
                "lipid_id": "OCTANOYL_C8",
            }],
            context,
        )
        direct = self.compiler.compile_operations(
            sequence,
            [
                *inherited,
                {
                    "type": "LIPIDATION",
                    "attachment_site": {"kind": "N_TERMINUS"},
                    "lipid_id": "OCTANOYL_C8",
                },
            ],
        )
        self.assertEqual(modified, direct)

    def test_context_allows_full_enantiomer_without_charging_inherited_edits(self) -> None:
        sequence = "KRLKKIGKVLKWI"
        inherited = [
            {"type": "C_TERMINAL_AMIDATION"},
            {"type": "N_TERMINAL_ACETYLATION"},
        ]
        parent = self.compiler.compile_operations(sequence, inherited)
        context = {
            "isomeric_smiles": parent.isomeric_smiles,
            "modification_events": [{"normalized_name": "ENDPOINTS"}],
            "reconstruction_operations": inherited,
        }
        operations = [
            {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": positions}
            for positions in ([1, 2], [3, 4], [5, 6], [8, 9], [10, 11], [12, 13])
        ]
        result = self.compiler.compile_with_parent_context(sequence, operations, context)
        self.assertIsNotNone(Chem.MolFromSmiles(result.isomeric_smiles))

    def test_glutamate_cycle_can_replace_an_inherited_terminal_amide(self) -> None:
        sequence = "VRLIVAVRIWRR"
        inherited = [{"type": "C_TERMINAL_AMIDATION"}]
        parent = self.compiler.compile_operations(sequence, inherited)
        result = self.compiler.compile_with_parent_context(
            sequence,
            [{
                "type": "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION",
                "template_id": "C_TERMINAL_GLU_SIDECHAIN_TO_N_TERMINUS",
            }],
            {
                "isomeric_smiles": parent.isomeric_smiles,
                "modification_events": [{"normalized_name": "C_TERMINAL_AMIDATION"}],
                "reconstruction_operations": inherited,
            },
        )
        self.assertIsNotNone(Chem.MolFromSmiles(result.isomeric_smiles))

    def test_lipidation_supports_lysine_sidechain(self) -> None:
        result = self.compiler.compile_operation(
            "AKAAA",
            {
                "type": "LIPIDATION",
                "attachment_site": {"kind": "LYS_SIDECHAIN", "position": 2},
                "lipid_id": "OCTANOYL_C8",
            },
        )
        molecule = Chem.MolFromSmiles(result.isomeric_smiles)
        self.assertIsNotNone(molecule)
        base = Chem.MolFromSequence("AKAAA")
        self.assertEqual(
            sum(atom.GetAtomicNum() == 6 for atom in molecule.GetAtoms())
            - sum(atom.GetAtomicNum() == 6 for atom in base.GetAtoms()),
            8,
        )

    def test_c_terminal_amidation_replaces_terminal_oxygen_with_nitrogen(self) -> None:
        base = Chem.MolFromSequence("ACDEF")
        modified = self.compiler.build_molecule(
            "ACDEF",
            {"type": "C_TERMINAL_AMIDATION"},
        )
        base_counts = self._element_counts(base)
        modified_counts = self._element_counts(modified)
        self.assertEqual(modified_counts[7], base_counts[7] + 1)
        self.assertEqual(modified_counts[8], base_counts[8] - 1)

    def test_disulfide_operation_forms_sulfur_sulfur_bond(self) -> None:
        modified = self.compiler.build_molecule(
            "ACACA",
            {"type": "DISULFIDE_BOND", "cysteine_positions": [2, 4]},
        )
        sulfur_bonds = [
            bond
            for bond in modified.GetBonds()
            if {bond.GetBeginAtom().GetAtomicNum(), bond.GetEndAtom().GetAtomicNum()}
            == {16}
        ]
        self.assertEqual(len(sulfur_bonds), 1)
        self.assertEqual(sulfur_bonds[0].GetBondType(), Chem.BondType.SINGLE)

    def test_d_isoleucine_and_threonine_flip_all_template_stereocenters(self) -> None:
        sequence = "AITAA"
        base = Chem.MolFromSequence(sequence)
        modified = self.compiler.build_molecule(
            sequence,
            {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2, 3]},
        )
        base_tags = self._stereo_tags(base)
        modified_tags = self._stereo_tags(modified)
        for key in ((2, "CA"), (2, "CB"), (3, "CA"), (3, "CB")):
            self.assertNotEqual(base_tags[key], modified_tags[key])
        self.assertEqual(
            Chem.MolToSmiles(base, canonical=True, isomericSmiles=False),
            Chem.MolToSmiles(modified, canonical=True, isomericSmiles=False),
        )

    def test_n_methylation_adds_one_carbon(self) -> None:
        base = Chem.MolFromSequence("AKAAA")
        modified = self.compiler.build_molecule(
            "AKAAA", {"type": "N_METHYLATION", "position": 2}
        )
        self.assertEqual(
            self._element_counts(modified)[6], self._element_counts(base)[6] + 1
        )

    def test_noncanonical_residue_templates_have_expected_element_changes(self) -> None:
        lysine_base = self._element_counts(Chem.MolFromSequence("AKAAA"))
        cases = {
            "ORNITHINE": -1,
            "D_ORNITHINE": -1,
            "DIAMINOBUTYRIC_ACID": -2,
            "D_DIAMINOBUTYRIC_ACID": -2,
            "DIAMINOPROPIONIC_ACID": -3,
        }
        for modification_type, carbon_delta in cases.items():
            modified = self.compiler.build_molecule(
                "AKAAA", {"type": modification_type, "position": 2}
            )
            counts = self._element_counts(modified)
            with self.subTest(modification_type=modification_type):
                self.assertEqual(counts[6], lysine_base[6] + carbon_delta)
                self.assertEqual(counts[7], lysine_base[7])

        methionine_base = self._element_counts(Chem.MolFromSequence("AMAAA"))
        norleucine = self._element_counts(
            self.compiler.build_molecule(
                "AMAAA", {"type": "NORLEUCINE", "position": 2}
            )
        )
        self.assertEqual(norleucine[6], methionine_base[6] + 1)
        self.assertEqual(norleucine.get(16, 0), methionine_base[16] - 1)

    def test_d_ornithine_and_d_dab_invert_alpha_stereochemistry(self) -> None:
        base = self._stereo_tags(Chem.MolFromSequence("AKAAA"))
        for modification_type in ("D_ORNITHINE", "D_DIAMINOBUTYRIC_ACID"):
            modified = self._stereo_tags(
                self.compiler.build_molecule(
                    "AKAAA", {"type": modification_type, "position": 2}
                )
            )
            with self.subTest(modification_type=modification_type):
                self.assertNotEqual(modified[(2, "CA")], base[(2, "CA")])

    def test_ring_forming_modifications_remove_one_oxygen(self) -> None:
        cases = [
            ("ACDEF", {"type": "HEAD_TO_TAIL_CYCLIZATION"}),
            (
                "AKAAE",
                {
                    "type": "LACTAM_BRIDGE",
                    "amine_position": 2,
                    "carboxyl_position": 5,
                },
            ),
        ]
        for sequence, operation in cases:
            base = Chem.MolFromSequence(sequence)
            modified = self.compiler.build_molecule(sequence, operation)
            with self.subTest(modification_type=operation["type"]):
                self.assertEqual(modified.GetNumAtoms(), base.GetNumAtoms() - 1)
                self.assertEqual(
                    sum(atom.GetAtomicNum() == 8 for atom in modified.GetAtoms()),
                    sum(atom.GetAtomicNum() == 8 for atom in base.GetAtoms()) - 1,
                )

    def test_document_keeps_failed_candidates(self) -> None:
        valid = self._candidate("ACDEF", {"type": "C_TERMINAL_AMIDATION"})
        invalid = self._candidate(
            "ACDEF",
            {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2]},
        )
        invalid["operation"]["positions"] = [99]
        document = {"schema_version": "1.1", "status": "SUCCESS", "candidates": [valid, invalid]}
        with tempfile.TemporaryDirectory() as temporary:
            result = self.compiler.compile_document(
                document,
                input_path=Path(temporary) / "input.json",
            )
        self.assertEqual(result["status"], "PARTIAL_SUCCESS")
        self.assertEqual(result["summary"]["compiled_count"], 1)
        self.assertEqual(result["summary"]["failed_count"], 1)
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual(result["candidates"][1]["structure_status"], "FAILED")

    def test_document_marks_but_keeps_structure_duplicates(self) -> None:
        candidate = self._candidate("ACDEF", {"type": "C_TERMINAL_AMIDATION"})
        document = {
            "schema_version": "1.1",
            "status": "SUCCESS",
            "candidates": [candidate, dict(candidate)],
        }
        with tempfile.TemporaryDirectory() as temporary:
            result = self.compiler.compile_document(
                document,
                input_path=Path(temporary) / "input.json",
            )
        self.assertEqual(result["summary"]["compiled_count"], 2)
        self.assertEqual(result["summary"]["unique_structure_count"], 1)
        self.assertEqual(result["summary"]["structure_duplicate_count"], 1)
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual(
            result["candidates"][1]["structure_duplicate_of"],
            candidate["candidate_id"],
        )

    def test_compatible_combination_compiles_and_document_schema_accepts_it(self) -> None:
        operations = [
            {"type": "C_TERMINAL_AMIDATION"},
            {"type": "N_METHYLATION", "position": 2},
        ]
        candidate = self._combined_candidate("AKAAA", operations)
        structure = self.compiler.compile_operations("AKAAA", operations)
        self.assertIsNotNone(Chem.MolFromSmiles(structure.isomeric_smiles))
        with tempfile.TemporaryDirectory() as temporary:
            result = self.compiler.compile_document(
                {"schema_version": "1.0", "status": "SUCCESS", "candidates": [candidate]},
                input_path=Path(temporary) / "combinations.json",
            )
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["summary"]["compiled_count"], 1)

    def test_conflicting_combination_is_rejected(self) -> None:
        with self.assertRaises(StructureCompilationError) as caught:
            self.compiler.compile_operations(
                "AKAAA",
                [
                    {"type": "N_TERMINAL_ACETYLATION"},
                    {
                        "type": "LIPIDATION",
                        "attachment_site": {"kind": "N_TERMINUS"},
                        "lipid_id": "OCTANOYL_C8",
                    },
                ],
            )
        self.assertEqual(caught.exception.code, "CHEMICAL_SITE_CONFLICT")

    def test_four_operations_compile_and_are_permutation_invariant(self) -> None:
        sequence = "ACKMDECK"
        operations = [
            {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2]},
            {"type": "DISULFIDE_BOND", "cysteine_positions": [2, 7]},
            {"type": "N_METHYLATION", "position": 2},
            {"type": "NORLEUCINE", "position": 4},
        ]
        forward = self.compiler.compile_operations(sequence, operations)
        reverse = self.compiler.compile_operations(sequence, operations[::-1])
        self.assertEqual(forward, reverse)
        self.assertIsNotNone(Chem.MolFromSmiles(forward.isomeric_smiles))

        normalized = normalize_operations(
            GenerationRuleValidator(), sequence, operations
        )
        candidate = self._combined_candidate(sequence, normalized)
        candidate["candidate_id"] = candidate_id(sequence, normalized)
        candidate["operation_count"] = 4
        candidate["distinct_modification_type_count"] = 4
        candidate["combination_depth"] = 4
        with tempfile.TemporaryDirectory() as temporary:
            document = self.compiler.compile_document(
                {"schema_version": "2.0", "status": "SUCCESS", "candidates": [candidate]},
                input_path=Path(temporary) / "quadruples.json",
            )
        self.assertEqual(document["schema_version"], "2.0")
        self.assertEqual(document["status"], "SUCCESS")

    def test_two_disulfides_compile(self) -> None:
        molecule = self.compiler.build_operations(
            "ACACACACA",
            [
                {"type": "DISULFIDE_BOND", "cysteine_positions": [2, 4]},
                {"type": "DISULFIDE_BOND", "cysteine_positions": [6, 8]},
            ],
        )
        sulfur_bonds = [
            bond
            for bond in molecule.GetBonds()
            if bond.GetBeginAtom().GetAtomicNum() == 16
            and bond.GetEndAtom().GetAtomicNum() == 16
        ]
        self.assertEqual(len(sulfur_bonds), 2)

    def test_repeated_n_methylation_and_residue_replacements_compile(self) -> None:
        methylated = self.compiler.build_operations(
            "AKKAA",
            [
                {"type": "N_METHYLATION", "position": 2},
                {"type": "N_METHYLATION", "position": 3},
            ],
        )
        base = Chem.MolFromSequence("AKKAA")
        self.assertEqual(
            self._element_counts(methylated)[6], self._element_counts(base)[6] + 2
        )

        replaced = self.compiler.build_operations(
            "AKKMM",
            [
                {"type": "ORNITHINE", "position": 2},
                {"type": "D_DIAMINOBUTYRIC_ACID", "position": 3},
                {"type": "NORLEUCINE", "position": 4},
                {"type": "NORLEUCINE", "position": 5},
            ],
        )
        self.assertIsNotNone(
            Chem.MolFromSmiles(
                Chem.MolToSmiles(replaced, canonical=True, isomericSmiles=True)
            )
        )

    def test_operation_hard_cap_is_rejected_before_structure_build(self) -> None:
        with self.assertRaises(StructureCompilationError) as caught:
            self.compiler.compile_operations(
                "AKKKKKKKKKA",
                [
                    {"type": "N_METHYLATION", "position": position}
                    for position in range(2, 11)
                ],
            )
        self.assertEqual(
            caught.exception.code, "COMBINATION_OPERATION_COUNT_INVALID"
        )

    def test_d_amino_acid_same_site_compatibility_compiles(self) -> None:
        cases = [
            (
                "ACAAA",
                {"type": "N_METHYLATION", "position": 2},
            ),
            (
                "ACACA",
                {"type": "DISULFIDE_BOND", "cysteine_positions": [2, 4]},
            ),
            (
                "AKAAA",
                {
                    "type": "LIPIDATION",
                    "attachment_site": {"kind": "LYS_SIDECHAIN", "position": 2},
                    "lipid_id": "OCTANOYL_C8",
                },
            ),
        ]
        for sequence, second in cases:
            with self.subTest(second=second["type"]):
                result = self.compiler.compile_operations(
                    sequence,
                    [
                        {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2]},
                        second,
                    ],
                )
                self.assertIsNotNone(Chem.MolFromSmiles(result.isomeric_smiles))

    def test_structure_template_registry_matches_generation_rules(self) -> None:
        self.assertEqual(self.compiler.metadata["template_version"], "1.2.0")
        self.assertEqual(
            set(self.compiler.templates["d_amino_acid_stereocenters"]),
            set("ACDEFHIKLMNPQRSTVWY"),
        )

    @staticmethod
    def _stereo_tags(molecule: Chem.Mol) -> dict[tuple[int, str], Chem.ChiralType]:
        result = {}
        for atom in molecule.GetAtoms():
            info = atom.GetPDBResidueInfo()
            if info is None:
                continue
            result[(info.GetResidueNumber(), info.GetName().strip())] = atom.GetChiralTag()
        return result

    @staticmethod
    def _element_counts(molecule: Chem.Mol) -> dict[int, int]:
        counts: dict[int, int] = {}
        for atom in molecule.GetAtoms():
            counts[atom.GetAtomicNum()] = counts.get(atom.GetAtomicNum(), 0) + 1
        return counts


if __name__ == "__main__":
    unittest.main()
