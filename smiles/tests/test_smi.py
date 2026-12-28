from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from smiles.smi import export_smi_document, export_smi_file


class SmiExporterTests(unittest.TestCase):
    def test_export_keeps_successes_and_duplicates_but_skips_failures(self) -> None:
        first_id = "a" * 64
        second_id = "b" * 64
        document = {
            "candidates": [
                {
                    "candidate_id": first_id,
                    "structure_status": "SUCCESS",
                    "isomeric_smiles": "N[C@@H](C)C(=O)O",
                },
                {
                    "candidate_id": second_id,
                    "structure_status": "SUCCESS",
                    "isomeric_smiles": "N[C@@H](C)C(=O)O",
                    "structure_duplicate_of": first_id,
                },
                {
                    "candidate_id": "c" * 64,
                    "structure_status": "FAILED",
                    "compilation_error": {"code": "TEST", "message": "test"},
                },
            ]
        }
        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "candidates.smi"
            summary = export_smi_document(document, output_path)
            lines = output_path.read_text(encoding="ascii").splitlines()

        self.assertEqual(
            lines,
            [
                f"N[C@@H](C)C(=O)O\t{first_id}",
                f"N[C@@H](C)C(=O)O\t{second_id}",
            ],
        )
        self.assertEqual(summary["input_candidate_count"], 3)
        self.assertEqual(summary["exported_count"], 2)
        self.assertEqual(summary["skipped_failed_count"], 1)
        self.assertEqual(summary["included_structure_duplicate_count"], 1)

    def test_file_export_rejects_uncompiled_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            input_path = Path(temporary) / "input.json"
            output_path = Path(temporary) / "output.smi"
            input_path.write_text(
                '{"candidates":[{"candidate_id":"' + "a" * 64 + '"}]}',
                encoding="ascii",
            )
            with self.assertRaisesRegex(ValueError, "structure_status"):
                export_smi_file(input_path, output_path)
            self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
