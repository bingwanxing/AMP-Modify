from __future__ import annotations

import json
import unittest

from single_agent.verify_exp4_exact import OUTPUT, compare_author_structure


class ExactLiteratureStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        source_dir = OUTPUT / "sources"
        if not all((source_dir / f"{case}_author_smiles.csv").exists()
                   for case in ("C4", "C8", "C10")):
            raise unittest.SkipTest("Primary author CSV supplements are not available")
        cls.cases = {case["case_id"]: case for case in json.loads(
            (OUTPUT / "current_structures.json").read_text(encoding="utf-8"))["cases"]}

    def compare(self, case_id: str) -> dict:
        return compare_author_structure(case_id, self.cases[case_id]["modified_smiles"],
                                        OUTPUT / "sources")

    def test_c4_author_staple_has_opposite_stereocenters_and_defined_alkene(self) -> None:
        result = self.compare("C4")
        self.assertEqual(result["verdict"], "proxy_staple_stereochemistry")
        self.assertTrue(result["full_atom_graph_match_ignoring_chirality_and_hydrogen_site"])
        self.assertEqual(len(result["chiral_center_mismatches"]), 2)
        self.assertEqual(result["author_specified_double_bond_stereo"], ["STEREOZ"])
        self.assertEqual(result["compiled_specified_double_bond_stereo"], [])

    def test_c8_is_exact_c2_author_smiles(self) -> None:
        result = self.compare("C8")
        self.assertEqual(result["verdict"], "exact_author_smiles")
        self.assertTrue(result["exact_isomeric_smiles_match"])
        self.assertEqual(result["author_formula"], "C76H131N27O14")

    def test_c10_only_histidine_tautomer_differs(self) -> None:
        result = self.compare("C10")
        self.assertEqual(result["verdict"], "histidine_tautomer_only_not_exact_smiles")
        self.assertEqual(result["author_formula"], result["compiled_formula"])
        self.assertTrue(result["full_atom_graph_match_ignoring_chirality_and_hydrogen_site"])
        self.assertEqual(result["chiral_center_mismatches"], [])
        self.assertEqual([(atom["compiled_H"], atom["author_H"])
                          for atom in result["hydrogen_site_mismatches"]], [(1, 0), (0, 1)])

    def test_primary_evidence_does_not_upgrade_c6_or_c7_to_exact(self) -> None:
        results = {case["case_id"]: case for case in json.loads(
            (OUTPUT / "exact_verification.json").read_text(encoding="utf-8"))["cases"]}
        self.assertEqual(results["C6"]["verdict"], "topology_supported_no_author_smiles")
        self.assertEqual(results["C7"]["verdict"], "proxy_peg_terminal_and_mass_mismatch")
        self.assertAlmostEqual(results["C7"]["mass_difference_reported_minus_compiled"], 44.013)


if __name__ == "__main__":
    unittest.main()
