from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from single_agent.model_client import PlannerModelResult
from single_agent.proposal_benchmark import (
    MeteredModelClient,
    _agent_proposal_slot_count,
    _agent_proposals,
    _build_method_result,
    _candidate_from_operations,
    _raw_response_schema,
    _validate_raw_proposal,
    benchmark_cases,
)
from single_agent.state import ToolObservation
from single_agent.tests.helpers import toy_state


class _FakeModelClient:
    def complete_json(self, **_: object) -> PlannerModelResult:
        return PlannerModelResult(
            payload={"ok": True},
            response_id="response-1",
            response_model="test-model",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )


class ProposalBenchmarkTests(unittest.TestCase):
    def test_benchmark_resolves_ten_answer_isolated_states(self) -> None:
        cases = benchmark_cases()

        self.assertEqual([item["case_id"] for item in cases], [f"C{i}" for i in range(1, 11)])
        self.assertTrue(all(Path(str(item["state"])).is_file() for item in cases))

    def test_raw_schema_requires_exactly_twenty_candidates(self) -> None:
        candidates = _raw_response_schema(2)["properties"]["candidates"]

        self.assertEqual(candidates["minItems"], 20)
        self.assertEqual(candidates["maxItems"], 20)
        self.assertEqual(
            candidates["items"]["properties"]["operations"]["maxItems"],
            2,
        )

    def test_raw_validation_counts_duplicate_and_invalid_proposals(self) -> None:
        state = toy_state()
        raw = {"operations": [{"type": "C_TERMINAL_AMIDATION"}]}
        first = _validate_raw_proposal(
            state,
            raw,
            proposal_index=1,
            batch_index=1,
            seen_signatures=set(),
        )
        duplicate = _validate_raw_proposal(
            state,
            raw,
            proposal_index=2,
            batch_index=1,
            seen_signatures={str(first["operation_signature"])},
        )
        invalid = _validate_raw_proposal(
            state,
            {"operations": [{"type": "N_METHYLATION", "position": 99}]},
            proposal_index=3,
            batch_index=1,
            seen_signatures=set(),
        )

        self.assertEqual(first["status"], "VALID_UNIQUE")
        self.assertEqual(duplicate["status"], "VALID_DUPLICATE")
        self.assertEqual(invalid["status"], "INVALID")

    def test_agent_consumes_unreturned_generation_slots(self) -> None:
        state = toy_state()
        candidate = _candidate_from_operations(
            state,
            [{"type": "C_TERMINAL_AMIDATION"}],
            hypothesis_id="H1",
        )
        observation = ToolObservation(
            id="T1_generate_candidates",
            tool="generate_candidates",
            query={"generation_budget": 3},
            result={"candidates": [candidate.to_dict()]},
            round=1,
        )
        state = replace(
            state,
            memory=replace(state.memory, tool_history=(observation,)),
        )

        proposals = _agent_proposals(state)

        self.assertEqual(_agent_proposal_slot_count(state), 3)
        self.assertEqual([item["status"] for item in proposals], [
            "VALID_UNIQUE",
            "NO_CANDIDATE",
            "NO_CANDIDATE",
        ])

    def test_method_result_uses_original_proposal_index_for_recall(self) -> None:
        state = toy_state()
        candidate = _candidate_from_operations(
            state,
            [{"type": "C_TERMINAL_AMIDATION"}],
            hypothesis_id="RAW_LLM",
        )
        signature = _validate_raw_proposal(
            state,
            {"operations": [{"type": "C_TERMINAL_AMIDATION"}]},
            proposal_index=51,
            batch_index=3,
            seen_signatures=set(),
        )["operation_signature"]
        proposals = [
            {
                "proposal_index": index,
                "status": "INVALID",
                "operation_signature": None,
            }
            for index in range(1, 51)
        ]
        proposals.append(
            {
                "proposal_index": 51,
                "status": "VALID_UNIQUE",
                "operation_signature": signature,
            }
        )
        result = _build_method_result(
            {
                "case_id": "TEST",
                "parent_name": "Test",
                "parent_sequence": state.task.source_sequence,
                "expected_operations": [{"type": "C_TERMINAL_AMIDATION"}],
            },
            method="raw_llm",
            proposals=proposals,
            candidates=(candidate,),
            evaluations={
                candidate.id: {
                    "candidate_id": candidate.id,
                    "target_score": 0.7,
                    "objective_delta": 0.1,
                    "secondary_scores": {
                        "pair_improve_probability": 0.7,
                        "pair_neutral_probability": 0.2,
                        "pair_worsen_probability": 0.1,
                    },
                    "uncertainty": 0.2,
                    "qualified": True,
                    "effect_direction": "improve",
                }
            },
            model_records=(),
            tool_call_count=1,
            extra={},
        )

        self.assertFalse(result["recall"]["recall_at_50"])
        self.assertTrue(result["recall"]["recall_at_75"])
        self.assertEqual(result["target"]["first_proposal_index"], 51)

    def test_metered_client_persists_usage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calls.json"
            client = MeteredModelClient(_FakeModelClient(), path, purpose="test")
            client.complete_json(
                system_prompt="system",
                user_prompt="user",
                schema={"type": "object"},
                schema_name="test",
            )

            self.assertEqual(client.records[0]["status"], "SUCCESS")
            self.assertEqual(client.records[0]["usage"]["total_tokens"], 15)
            self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
