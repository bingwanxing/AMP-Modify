"""Checks for the isolated Q3 asset set; run with Q3 environment variables."""

import json
import unittest

from rdkit import Chem

from experiments.q3_ikq.run import ASSETS, CASE, _filtered_knowledge_db, OUTPUT
from generation.validator import ASSETS_ROOT, GenerationRuleValidator
from single_agent.modification_space import compile_generation_constraints, enumerate_operations
from single_agent.planner import EditStrategy
from single_agent.state import StateStore
from smiles.compiler import CandidateStructureCompiler


class Q3AssetTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(ASSETS_ROOT, ASSETS / "generation")
        self.compiler = CandidateStructureCompiler()
        self.case = json.loads((CASE / "search_case.json").read_text(encoding="utf-8"))
        self.ids = GenerationRuleValidator().registry["modifications"]["LIPIDATION"]["lipid_ids"]

    def test_ten_n_terminal_structures_round_trip_and_double_bond_z(self):
        smiles = []
        for lipid_id in self.ids:
            with self.subTest(lipid_id=lipid_id):
                structure = self.compiler.compile_with_parent_context(
                    "IKQVKKLFKK", [{"type": "LIPIDATION", "attachment_site": {"kind": "N_TERMINUS"}, "lipid_id": lipid_id}],
                    self.case["task"]["parent_chemical_context"],
                )
                molecule = Chem.MolFromSmiles(structure.isomeric_smiles)
                self.assertIsNotNone(molecule)
                self.assertEqual(Chem.MolToSmiles(molecule, isomericSmiles=True), structure.isomeric_smiles)
                smiles.append(structure.isomeric_smiles)
                if lipid_id == "SEVENTEEN_METHYL_13Z_OCTADECENOYL_C18":
                    self.assertIn(Chem.BondStereo.STEREOZ, [bond.GetStereo() for bond in molecule.GetBonds()])
        self.assertEqual(len(set(smiles)), 10)

    def test_all_60_lipid_operations_are_legal(self):
        state = StateStore.load(CASE / "q3_ikq_state.json")
        constraints = compile_generation_constraints(state, EditStrategy(edit_types=("LIPIDATION",)))
        ops = enumerate_operations(constraints)
        self.assertEqual(constraints.context["applicable_modifications"]["LIPIDATION"]["type_cap"], 60)
        self.assertEqual(len(ops), 60)
        self.assertEqual(sum(item["attachment_site"]["kind"] == "N_TERMINUS" for item in ops), 10)

    def test_knowledge_blocklist_is_excluded(self):
        audit = _filtered_knowledge_db(OUTPUT / "knowledge_filtered.sqlite")
        self.assertGreater(audit["removed"]["source_records"], 0)


if __name__ == "__main__":
    unittest.main()
