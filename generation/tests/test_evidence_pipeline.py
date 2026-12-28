from __future__ import annotations

import hashlib
import json
import unittest
from typing import Any

from generation.config import GenerationConfig
from generation.model_client import ModelResult
from generation.pipeline import CandidateGenerator
from generation.validator import canonical_json
from knowledge.evidence import finalize_bundle
from knowledge.features import sequence_features
from knowledge.retrieval_config import RETRIEVAL_CONFIG_VERSION, retrieval_config_snapshot


REQUEST = {
    "parent_sequence": "ACKAA",
    "allowed_modifications": ["C_TERMINAL_AMIDATION"],
    "candidate_budget": 1,
    "design_objective": {
        "target_family": "STAPHYLOCOCCACEAE",
        "relative_to": "PARENT",
        "objectives": [
            {
                "property": "ANTIMICROBIAL_ACTIVITY",
                "desired_trend": "IMPROVE",
                "priority": 1,
            }
        ],
    },
}


class StaticProvider:
    def build_bundle(self, query: dict[str, Any]) -> dict[str, Any]:
        return finalize_bundle(
            {
                "knowledge_version": "test-1.0.0",
                "retrieval_config_version": RETRIEVAL_CONFIG_VERSION,
                "retrieval_config": retrieval_config_snapshot(),
                "query_summary": {
                    "modification_type": query["modification_type"],
                    "target_family": query["target_family"],
                    "assay_specificity": "FAMILY_ONLY",
                },
                "coverage": {
                    "status": "HIGH_CONFIDENCE_AVAILABLE",
                    "eligible_evidence_count": 1,
                    "quality_counts": {"A": 1},
                    "source_counts": {"dbaasp": 1},
                    "limitations": [],
                },
                "parent_features": sequence_features(query["parent_sequence"]),
                "modification_prior": {"evidence_count": 1},
                "examples": [
                    {
                        "evidence_id": "EV_000000000000000000000001",
                        "historical_parent": "ACKAK",
                        "historical_operation": {"type": "C_TERMINAL_AMIDATION"},
                        "target_family": query["target_family"],
                        "observed_effect": "IMPROVE",
                        "evidence_quality": "A",
                        "relevance": {"sequence_identity": 0.8},
                        "limitations": [],
                    }
                ],
            }
        )


class FailingProvider:
    def build_bundle(self, query: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("broken store")


class EvidenceAwareClient:
    def __init__(self, invalid_id: bool = False):
        self.invalid_id = invalid_id
        self.calls = 0

    def complete_json(self, **kwargs: Any) -> ModelResult:
        self.calls += 1
        prompt = json.loads(kwargs["user_prompt"])
        examples = prompt["evidence_bundle"]["examples"]
        if self.invalid_id:
            evidence_ids = ["EV_ffffffffffffffffffffffff"]
            basis = "MATCHED_PAIR_ONLY"
        elif examples:
            evidence_ids = [examples[0]["evidence_id"]]
            basis = "MATCHED_PAIR_AND_FEATURES"
        else:
            evidence_ids = []
            basis = "RULES_ONLY_NO_EVIDENCE"
        return ModelResult(
            {
                "instructions": [
                    {
                        "operation": {"type": "C_TERMINAL_AMIDATION"},
                        "supporting_evidence_ids": evidence_ids,
                        "selection_basis": basis,
                    }
                ]
            },
            "test",
            "fake",
            None,
        )


class EvidencePipelineTests(unittest.TestCase):
    def test_valid_reference_is_traced_without_changing_candidate_identity(self):
        client = EvidenceAwareClient()
        result = CandidateGenerator(
            GenerationConfig(api_key="fake"),
            model_client=client,
            evidence_provider=StaticProvider(),
            sleep_fn=lambda _: None,
        ).generate(REQUEST)
        candidate = result["candidates"][0]
        expected = hashlib.sha256(
            f"ACKAA\n{canonical_json({'type': 'C_TERMINAL_AMIDATION'})}".encode("ascii")
        ).hexdigest()
        self.assertEqual(candidate["candidate_id"], expected)
        self.assertEqual(candidate["selection_trace"]["knowledge_version"], "test-1.0.0")
        self.assertEqual(
            candidate["selection_trace"]["supporting_evidence_ids"],
            ["EV_000000000000000000000001"],
        )

    def test_invalid_reference_consumes_stage2_retry_budget(self):
        client = EvidenceAwareClient(invalid_id=True)
        result = CandidateGenerator(
            GenerationConfig(api_key="fake"),
            model_client=client,
            evidence_provider=StaticProvider(),
            sleep_fn=lambda _: None,
        ).generate(REQUEST)
        self.assertEqual(result["status"], "GENERATION_FAILED")
        self.assertEqual(result["generation_failures"][0]["code"], "EVIDENCE_REFERENCE_INVALID")
        self.assertEqual(client.calls, 3)

    def test_optional_store_failure_degrades_to_rules_only(self):
        client = EvidenceAwareClient()
        result = CandidateGenerator(
            GenerationConfig(api_key="fake"),
            model_client=client,
            evidence_provider=FailingProvider(),
            sleep_fn=lambda _: None,
        ).generate(REQUEST)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(
            result["candidates"][0]["selection_trace"]["evidence_coverage_status"],
            "KNOWLEDGE_UNAVAILABLE",
        )

    def test_required_store_failure_fails_before_model_call(self):
        client = EvidenceAwareClient()
        result = CandidateGenerator(
            GenerationConfig(
                api_key="fake",
                knowledge_database="unused.sqlite",
                knowledge_required=True,
            ),
            model_client=client,
            evidence_provider=FailingProvider(),
            sleep_fn=lambda _: None,
        ).generate(REQUEST)
        self.assertEqual(result["status"], "GENERATION_FAILED")
        self.assertEqual(result["generation_failures"][0]["code"], "KNOWLEDGE_STORE_INVALID")
        self.assertEqual(client.calls, 0)


if __name__ == "__main__":
    unittest.main()
