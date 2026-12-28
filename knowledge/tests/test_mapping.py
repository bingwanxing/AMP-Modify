from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path

from generation.validator import GenerationRuleValidator
from knowledge.mapping import map_dbaasp_row, map_supplement_row
from knowledge.xlsx import iter_sheet_rows


ROOT = Path(__file__).resolve().parents[2]


class XlsxAndMappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validator = GenerationRuleValidator()

    def test_inline_string_xlsx_reader_preserves_empty_cells(self) -> None:
        workbook = (
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="data" sheetId="1" r:id="rId1"/></sheets></workbook>'
        )
        relationships = (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="worksheet" Target="/xl/worksheets/sheet1.xml"/>'
            '</Relationships>'
        )
        worksheet = (
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="inlineStr"><is><t>a</t></is></c>'
            '<c r="B1" t="inlineStr"><is><t>b</t></is></c>'
            '<c r="C1" t="inlineStr"><is><t>c</t></is></c></row>'
            '<row r="2"><c r="A2" t="inlineStr"><is><t>x</t></is></c>'
            '<c r="C2"><v>3</v></c></row></sheetData></worksheet>'
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.xlsx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("xl/workbook.xml", workbook)
                archive.writestr("xl/_rels/workbook.xml.rels", relationships)
                archive.writestr("xl/worksheets/sheet1.xml", worksheet)
            self.assertEqual(list(iter_sheet_rows(path, "data")), [{"a": "x", "b": None, "c": "3"}])

    def test_dbaasp_mapping_is_parameter_strict(self) -> None:
        base = {
            "parent_display_sequence": "ACKAA",
            "parent_modification_signature": "[]",
        }
        supported = {
            **base,
            "modified_modification_signature": json.dumps(
                [
                    {
                        "after": "C12",
                        "before": "",
                        "chain": "record",
                        "macro_category": "PENDANT_GROUP",
                        "name": "LIPIDATION",
                        "position": "N-terminus",
                    }
                ]
            ),
        }
        excluded = {
            **base,
            "modified_modification_signature": supported["modified_modification_signature"].replace("C12", "C6"),
        }
        result = map_dbaasp_row(supported, self.validator)
        self.assertEqual(result.status, "NORMALIZED")
        self.assertEqual(result.operation["lipid_id"], "DODECANOYL_C12")
        self.assertEqual(map_dbaasp_row(excluded, self.validator).status, "EXCLUDED")

    def test_supplement_mapping_distinguishes_role_from_quality(self) -> None:
        row = {
            "modification_class": "amidation",
            "parent_sequence_normalized": "ACKAA",
            "modified_sequence_normalized": "ACKAA",
            "use_tier": "training_augmentation",
            "quality": "source_exact",
        }
        result = map_supplement_row(row, self.validator)
        self.assertEqual(result.status, "NORMALIZED")
        self.assertEqual(result.operation, {"type": "C_TERMINAL_AMIDATION"})

    def test_frozen_v6_row_level_mapping_counts(self) -> None:
        paths = sorted(ROOT.glob("amp_modification_*_v6.xlsx"))
        if len(paths) != 3:
            self.skipTest("frozen V6 workbooks are not present")
        dbaasp = Counter()
        supplement = Counter()
        for path in paths:
            for row in iter_sheet_rows(path, "pair_auxiliary"):
                if row.get("source_collection_label") == "dbaasp":
                    dbaasp[map_dbaasp_row(row, self.validator).status] += 1
            for row in iter_sheet_rows(path, "supplement_source_pairs"):
                supplement[map_supplement_row(row, self.validator).status] += 1
        self.assertEqual(dbaasp, Counter({"NORMALIZED": 496, "EXCLUDED": 66}))
        self.assertEqual(
            supplement,
            Counter(
                {
                    "NORMALIZED": 10,
                    "NORMALIZED_WITH_LIMITATIONS": 9,
                    "QUARANTINED": 15,
                    "EXCLUDED": 69,
                }
            ),
        )


if __name__ == "__main__":
    unittest.main()
