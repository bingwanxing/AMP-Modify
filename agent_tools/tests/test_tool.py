from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_tools.tool import AGENT_TOOLS, PROJECT_ROOT, as_chat_completions_tools, execute_tool


class FakeGenerator:
    def __init__(self) -> None:
        self.request: dict | None = None

    def generate(self, raw_request: dict) -> dict:
        self.request = raw_request
        return {"status": "SUCCESS", "candidates": []}


class FakeScreeningService:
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


class AgentToolTests(unittest.TestCase):
    def test_contracts_are_exactly_the_five_minimal_tools(self) -> None:
        self.assertEqual(
            [tool["name"] for tool in AGENT_TOOLS],
            [
                "knowledge_retrieval",
                "analyze_sequence",
                "generate_candidates",
                "check_constraints",
                "evaluate_candidates",
            ],
        )
        self.assertEqual(
            {tool["name"] for tool in AGENT_TOOLS if tool["strict"]},
            {"analyze_sequence", "evaluate_candidates"},
        )
        self.assertEqual(len(as_chat_completions_tools()), 5)

    def test_generation_adapter_preserves_existing_request_contract(self) -> None:
        generator = FakeGenerator()
        request = {"parent_sequence": "KWLKKL"}
        result = execute_tool("generate_candidates", {"request": request}, generator=generator)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(generator.request, request)

    def test_constraint_checker_normalizes_and_reports_conflicts(self) -> None:
        result = execute_tool(
            "check_constraints",
            {
                "parent_sequence": "KACDEK",
                "max_operations": None,
                "candidates": [
                    {"operation": {"type": "N_METHYLATION", "position": 2}},
                    {
                        "operations": [
                            {"type": "C_TERMINAL_AMIDATION"},
                            {"type": "HEAD_TO_TAIL_CYCLIZATION"},
                        ]
                    },
                ],
            },
        )
        self.assertEqual(result["status"], "PARTIAL_SUCCESS")
        self.assertTrue(result["candidates"][0]["valid"])
        self.assertFalse(result["candidates"][1]["valid"])
        self.assertEqual(result["candidates"][1]["violations"][0]["code"], "CHEMICAL_SITE_CONFLICT")

    def test_knowledge_retrieval_reads_versioned_artifact(self) -> None:
        result = execute_tool(
            "knowledge_retrieval",
            {
                "parent_sequence": "KLLKKLLK",
                "target_family": "Staphylococcaceae",
                "modification_types": ["C_TERMINAL_AMIDATION"],
                "target_species": None,
                "assay_context": None,
                "objectives": [],
                "exclude_evidence_ids": [],
                "knowledge_database": None,
                "allow_rules_fallback": False,
            },
        )
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["source"]["mode"], "SQLITE")
        self.assertEqual(len(result["bundles"]), 1)

    def test_evaluator_adapter_uses_existing_screening_contract(self) -> None:
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as temporary:
            root = Path(temporary)
            input_path = root / "structures.json"
            output_path = root / "screening.json"
            input_path.write_text('{"candidates": []}', encoding="utf-8")
            result = execute_tool(
                "evaluate_candidates",
                {
                    "input_path": str(input_path.relative_to(PROJECT_ROOT)),
                    "target_family": "Staphylococcaceae",
                    "output_path": str(output_path.relative_to(PROJECT_ROOT)),
                    "top_k": 1,
                    "include_structure_duplicates": False,
                },
                screening_service=FakeScreeningService(),
            )
            self.assertEqual(result["status"], "SUCCESS")
            self.assertTrue(output_path.is_file())


if __name__ == "__main__":
    unittest.main()
