from __future__ import annotations

import unittest

from rdkit import Chem

from generation.modification_events import modification_event_from_operation
from smiles.compiler import CandidateStructureCompiler


class LiteratureCaseCompilationTests(unittest.TestCase):
    """Capability acceptance for the ten cases in jiayifilter/docs/case_literature.md."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.compiler = CandidateStructureCompiler()

    def _modified_parent_context(
        self,
        sequence: str,
        inherited_operations: list[dict],
    ) -> dict:
        parent = self.compiler.compile_operations(
            sequence,
            inherited_operations,
            max_operations=len(inherited_operations),
        )
        return {
            "isomeric_smiles": parent.isomeric_smiles,
            "modification_events": [
                modification_event_from_operation(operation)
                for operation in inherited_operations
            ],
            "reconstruction_operations": inherited_operations,
        }

    def test_all_ten_literature_cases_compile_from_the_correct_parent(self) -> None:
        c_terminal_amide = {"type": "C_TERMINAL_AMIDATION"}
        n_terminal_acetyl = {"type": "N_TERMINAL_ACETYLATION"}
        cases = [
            {
                "case_id": "C1",
                "sequence": "VAIALKAAHYHTHKE",
                "inherited": [],
                "delta": [n_terminal_acetyl],
            },
            {
                "case_id": "C2",
                "sequence": "RRRRFFFF",
                "inherited": [],
                "delta": [
                    {
                        "type": "D_AMINO_ACID_SUBSTITUTION",
                        "positions": [2, 4],
                    },
                    {
                        "type": "D_AMINO_ACID_SUBSTITUTION",
                        "positions": [6, 8],
                    },
                ],
            },
            {
                "case_id": "C3",
                "sequence": "GIGAVLKVLTTGLPALISWIKRKRQQ",
                "inherited": [c_terminal_amide],
                "delta": [
                    {
                        "type": "LIPIDATION",
                        "attachment_site": {"kind": "N_TERMINUS"},
                        "lipid_id": "OCTANOYL_C8",
                    }
                ],
            },
            {
                "case_id": "C4",
                "sequence": "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",
                "inherited": [c_terminal_amide, n_terminal_acetyl],
                "delta": [
                    {
                        "type": "HYDROCARBON_STAPLE",
                        "positions": [33, 37],
                        "staple_id": "S5_I_I4",
                    }
                ],
            },
            {
                "case_id": "C5",
                "sequence": "RILSILRHQ",
                "inherited": [c_terminal_amide],
                "delta": [
                    {
                        "type": "LIPIDATION",
                        "attachment_site": {"kind": "N_TERMINUS"},
                        "lipid_id": "OCTANOYL_C8",
                    }
                ],
            },
            {
                "case_id": "C6",
                "sequence": "GIGAVLKVLTTGLPALISWIKRKRQQ",
                "inherited": [c_terminal_amide],
                "delta": [
                    {
                        "type": "NONCANONICAL_RESIDUE_SUBSTITUTION",
                        "position": 13,
                        "residue_id": "AHX",
                    }
                ],
            },
            {
                "case_id": "C7",
                "sequence": "VRLIVAVRIWRR",
                "inherited": [c_terminal_amide],
                "delta": [
                    {
                        "type": "PEGYLATION",
                        "attachment_site": {"kind": "N_TERMINUS"},
                        "peg_id": "MPEG6_ACETYL",
                    }
                ],
            },
            {
                "case_id": "C8",
                "sequence": "VRLIVAVRIWRR",
                "inherited": [c_terminal_amide],
                "delta": [
                    {
                        "type": "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION",
                        "template_id": "C_TERMINAL_GLU_SIDECHAIN_TO_N_TERMINUS",
                    }
                ],
            },
            {
                "case_id": "C9",
                "sequence": "KRLKKIGKVLKWI",
                "inherited": [c_terminal_amide, n_terminal_acetyl],
                "delta": [
                    {
                        "type": "D_AMINO_ACID_SUBSTITUTION",
                        "positions": [1, 2],
                    },
                    {
                        "type": "D_AMINO_ACID_SUBSTITUTION",
                        "positions": [3, 4],
                    },
                    {
                        "type": "D_AMINO_ACID_SUBSTITUTION",
                        "positions": [5, 6],
                    },
                    {
                        "type": "D_AMINO_ACID_SUBSTITUTION",
                        "positions": [8, 9],
                    },
                    {
                        "type": "D_AMINO_ACID_SUBSTITUTION",
                        "positions": [10, 11],
                    },
                    {
                        "type": "D_AMINO_ACID_SUBSTITUTION",
                        "positions": [12, 13],
                    },
                ],
            },
            {
                "case_id": "C10",
                "sequence": "RAGLQFPVGRVHRLLRK",
                "inherited": [c_terminal_amide],
                "delta": [
                    {
                        "type": "BRANCHED_LIPIDATION",
                        "attachment_site": {"kind": "N_TERMINUS"},
                        "scaffold_id": "LYS_BIS_ACYL",
                        "lipid_id": "OCTANOYL_C8",
                    }
                ],
            },
        ]

        self.assertEqual([case["case_id"] for case in cases], [f"C{i}" for i in range(1, 11)])
        structure_keys: set[str] = set()
        for case in cases:
            sequence = case["sequence"]
            inherited = case["inherited"]
            with self.subTest(case_id=case["case_id"]):
                if inherited:
                    parent_context = self._modified_parent_context(sequence, inherited)
                    parent_key = self.compiler.canonicalize_isomeric_smiles(
                        parent_context["isomeric_smiles"]
                    ).structure_key
                    result = self.compiler.compile_with_parent_context(
                        sequence,
                        case["delta"],
                        parent_context,
                    )
                else:
                    parent_key = self.compiler.compile_parent(sequence).structure_key
                    result = self.compiler.compile_operations(
                        sequence,
                        case["delta"],
                        max_operations=len(case["delta"]),
                    )
                molecule = Chem.MolFromSmiles(result.isomeric_smiles)
                self.assertIsNotNone(molecule)
                self.assertEqual(len(Chem.GetMolFrags(molecule)), 1)
                self.assertNotEqual(result.structure_key, parent_key)
                structure_keys.add(result.structure_key)

        self.assertEqual(len(structure_keys), 10)


if __name__ == "__main__":
    unittest.main()
