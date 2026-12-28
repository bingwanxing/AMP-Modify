from __future__ import annotations

import json
import unittest

from single_agent.consolidate_exp4_records import OUTPUT, consolidate


class ConsolidateExp4RecordsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.document = consolidate()
        cls.by_id = {case["case_id"]: case for case in cls.document["cases"]}

    def test_all_exp4_cases_have_structures_operations_and_events(self) -> None:
        self.assertEqual(self.document["case_ids"], ["C4", "C6", "C7", "C8", "C10"])
        for case in self.document["cases"]:
            with self.subTest(case_id=case["case_id"]):
                modifications = case["modifications"]
                self.assertEqual(
                    len(modifications["all_operations"]), len(modifications["events"]))
                self.assertEqual(
                    modifications["all_operations"],
                    [entry["operation"] for entry in modifications["events"]])
                self.assertTrue(case["structures"]["compiled_modified_smiles"])
                self.assertTrue(case["modifications"]["events"])

    def test_compiled_structures_match_existing_audit(self) -> None:
        structures = json.loads((OUTPUT / "current_structures.json").read_text())
        by_id = {case["case_id"]: case for case in structures["cases"]}
        for case_id, record in self.by_id.items():
            self.assertEqual(record["structures"]["compiled_modified_smiles"],
                             by_id[case_id]["modified_smiles"])

    def test_author_smiles_availability_is_explicit(self) -> None:
        self.assertIsNotNone(self.by_id["C4"]["structures"]["author_modified_smiles"])
        self.assertIsNotNone(self.by_id["C8"]["structures"]["author_modified_smiles"])
        self.assertIsNotNone(self.by_id["C10"]["structures"]["author_modified_smiles"])
        self.assertIsNone(self.by_id["C6"]["structures"]["author_modified_smiles"])
        self.assertIsNone(self.by_id["C7"]["structures"]["author_modified_smiles"])

    def test_manifest_metadata_uses_current_c7_label(self) -> None:
        self.assertEqual(self.by_id["C7"]["literature_effect_direction"], "neutral")


if __name__ == "__main__":
    unittest.main()
