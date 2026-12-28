from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from filtering.config import PROJECT_ROOT
from filtering.tool import SCREEN_AMP_CANDIDATES_TOOL, execute_tool


class FakeService:
    def screen_file(self, input_path: Path, output_path: Path, **kwargs):
        report = {
            "status": "SUCCESS",
            "target_family_head": kwargs["target_family"],
            "summary": {"screened_candidate_count": 1},
            "candidates": [
                {
                    "candidate_id": "a" * 64,
                    "jury": {"rank": 1, "score_pair_first": 0.5},
                    "activity": {"modified_raw_expected_code": 1.2},
                    "effect": {"raw_delta": -1.1},
                    "guidance": {"label": "likely_improvement"},
                }
            ],
        }
        output_path.write_text(json.dumps(report), encoding="utf-8")
        return report


class ToolTests(unittest.TestCase):
    def test_tool_contract_is_strict_and_family_bounded(self) -> None:
        self.assertTrue(SCREEN_AMP_CANDIDATES_TOOL["strict"])
        parameters = SCREEN_AMP_CANDIDATES_TOOL["parameters"]
        self.assertEqual(set(parameters["required"]), set(parameters["properties"]))
        family = parameters["properties"]["target_family_head"]
        self.assertEqual(len(family["enum"]), 7)

    def test_dispatcher_returns_compact_shortlist(self) -> None:
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as temporary:
            root = Path(temporary)
            input_path = root / "structures.json"
            output_path = root / "screening.json"
            input_path.write_text('{"candidates": []}', encoding="utf-8")
            result = execute_tool(
                "screen_amp_candidates",
                {
                    "input_path": str(input_path.relative_to(PROJECT_ROOT)),
                    "output_path": str(output_path.relative_to(PROJECT_ROOT)),
                    "target_family_head": "Staphylococcaceae",
                    "top_k": 1,
                },
                service=FakeService(),
            )
            self.assertEqual(result["status"], "SUCCESS")
            self.assertEqual(len(result["shortlist"]), 1)
            self.assertTrue(output_path.is_file())

    def test_dispatcher_rejects_paths_outside_workspace(self) -> None:
        with self.assertRaises(ValueError):
            execute_tool(
                "screen_amp_candidates",
                {
                    "input_path": "/tmp/not-in-workspace.json",
                    "target_family_head": "Staphylococcaceae",
                },
                service=FakeService(),
            )


if __name__ == "__main__":
    unittest.main()
