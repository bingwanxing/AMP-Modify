from __future__ import annotations

import json
import itertools
import threading
import unittest
from collections import defaultdict
from typing import Any
from unittest.mock import MagicMock, patch

from generation.config import GenerationConfig
from generation.model_client import (
    ModelCallError,
    ModelResult,
    OpenAIModelClient,
    inline_schema_refs,
    load_structured_output_schema,
)
from generation.pipeline import CandidateGenerator, deterministic_stage1_plan
from generation.prompts import build_stage1_prompt, build_stage2_prompt
from generation.renderer import render_display_sequence
from generation.validator import ROOT, GenerationRuleValidator, canonical_json


DESIGN_OBJECTIVE = {
    "target_family": "STAPHYLOCOCCACEAE",
    "relative_to": "PARENT",
    "objectives": [
        {
            "property": "ANTIMICROBIAL_ACTIVITY",
            "desired_trend": "IMPROVE",
            "priority": 1,
        },
        {
            "property": "HEMOLYTIC_SAFETY",
            "desired_trend": "PRESERVE_OR_IMPROVE",
            "priority": 2,
        },
    ],
}


def stage2_instruction(
    operation: dict[str, Any], evidence_bundle: dict[str, Any] | None = None
) -> dict[str, Any]:
    examples = (evidence_bundle or {}).get("examples", [])
    evidence_ids = [examples[0]["evidence_id"]] if examples else []
    return {
        "operation": operation,
        "supporting_evidence_ids": evidence_ids,
        "selection_basis": "MATCHED_PAIR_AND_FEATURES" if evidence_ids else "RULES_ONLY_NO_EVIDENCE",
    }


class LegalSpaceFakeClient:
    def __init__(self) -> None:
        self.calls = 0
        self.calls_by_type: dict[str, int] = defaultdict(int)
        self.lock = threading.Lock()

    def complete_json(self, **kwargs: Any) -> ModelResult:
        prompt = json.loads(kwargs["user_prompt"])
        with self.lock:
            self.calls += 1
        if prompt["task"] == "allocate_candidate_quotas":
            tasks = [
                {
                    "modification_type": item["modification_type"],
                    "candidate_quota": 1,
                }
                for item in prompt["applicable_modifications"]
            ]
            return ModelResult({"tasks": tasks}, "stage1", "fake", None)

        modification_type = prompt["modification_type"]
        with self.lock:
            self.calls_by_type[modification_type] += 1
        legal = prompt["legal_space"]
        accepted = {canonical_json(item) for item in prompt["already_accepted_operations"]}
        operations = self._operations(modification_type, legal)
        selected = [item for item in operations if canonical_json(item) not in accepted]
        count = prompt["requested_count"]
        return ModelResult(
            {"instructions": [
                stage2_instruction(item, prompt.get("evidence_bundle"))
                for item in selected[:count]
            ]},
            f"fake-{modification_type}",
            "fake",
            None,
        )

    @staticmethod
    def _operations(modification_type: str, legal: dict[str, Any]) -> list[dict[str, Any]]:
        if modification_type in {
            "C_TERMINAL_AMIDATION",
            "N_TERMINAL_ACETYLATION",
            "HEAD_TO_TAIL_CYCLIZATION",
        }:
            return [{"type": modification_type}]
        if modification_type == "PEGYLATION":
            return [{
                "type": modification_type,
                "attachment_site": legal["legal_attachment_sites"][0],
                "peg_id": legal["legal_peg_ids"][0],
            }]
        if modification_type == "GLYCOSYLATION":
            return [{"type": modification_type, "glycan_id": legal["legal_glycan_ids"][0]}]
        if modification_type == "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION":
            return [{"type": modification_type, "template_id": legal["legal_template_ids"][0]}]
        if modification_type == "BRANCHED_LIPIDATION":
            return [{
                "type": modification_type,
                "attachment_site": legal["legal_attachment_sites"][0],
                "scaffold_id": legal["legal_scaffold_ids"][0],
                "lipid_id": legal["legal_lipid_ids"][0],
            }]
        if modification_type == "D_AMINO_ACID_SUBSTITUTION":
            singles = [
                {"type": modification_type, "positions": [position]}
                for position in legal["legal_positions"]
            ]
            pairs = [
                {"type": modification_type, "positions": list(pair)}
                for pair in itertools.combinations(legal["legal_positions"], 2)
            ]
            return [singles[0], pairs[0], *singles[1:], *pairs[1:]]
        if modification_type == "LIPIDATION":
            operations = [
                {
                    "type": modification_type,
                    "attachment_site": site,
                    "lipid_id": lipid,
                }
                for site in legal["legal_attachment_sites"]
                for lipid in legal["legal_lipid_ids"]
            ]
            first_n_terminus = next(
                operation
                for operation in operations
                if operation["attachment_site"]["kind"] == "N_TERMINUS"
            )
            first_lys_sidechain = next(
                (
                    operation
                    for operation in operations
                    if operation["attachment_site"]["kind"] == "LYS_SIDECHAIN"
                ),
                None,
            )
            leading = [first_n_terminus]
            if first_lys_sidechain is not None:
                leading.append(first_lys_sidechain)
            selected = {canonical_json(operation) for operation in leading}
            return [
                *leading,
                *(operation for operation in operations if canonical_json(operation) not in selected),
            ]
        if modification_type == "DISULFIDE_BOND":
            return [
                {"type": modification_type, "cysteine_positions": list(pair)}
                for pair in itertools.combinations(legal["legal_cysteine_positions"], 2)
            ]
        if modification_type == "HYDROCARBON_STAPLE":
            return [
                {
                    "type": modification_type,
                    "positions": pair,
                    "staple_id": legal["legal_staple_ids"][0],
                }
                for pair in legal["legal_position_pairs"]
            ]
        if modification_type == "NONCANONICAL_RESIDUE_SUBSTITUTION":
            return [
                {
                    "type": modification_type,
                    "position": position,
                    "residue_id": residue_id,
                }
                for position in legal["legal_positions"]
                for residue_id in legal["legal_residue_ids"]
            ]
        if modification_type in {
            "N_METHYLATION",
            "ORNITHINE",
            "D_ORNITHINE",
            "DIAMINOBUTYRIC_ACID",
            "D_DIAMINOBUTYRIC_ACID",
            "DIAMINOPROPIONIC_ACID",
            "NORLEUCINE",
        }:
            return [
                {"type": modification_type, "position": position}
                for position in legal["legal_positions"]
            ]
        return [
            {
                "type": modification_type,
                "amine_position": amine,
                "carboxyl_position": carboxyl,
            }
            for amine in legal["legal_amine_positions"]
            for carboxyl in legal["legal_carboxyl_positions"]
            if legal["minimum_sequence_span"]
            <= abs(amine - carboxyl)
            <= legal["maximum_sequence_span"]
        ]


class PartialThenFailureClient(LegalSpaceFakeClient):
    def complete_json(self, **kwargs: Any) -> ModelResult:
        prompt = json.loads(kwargs["user_prompt"])
        if prompt["task"] != "select_modification_instructions":
            return super().complete_json(**kwargs)
        with self.lock:
            self.calls += 1
        if self.calls == 1:
            return ModelResult(
                {
                    "instructions": [
                        stage2_instruction(
                            {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [1]},
                            prompt.get("evidence_bundle"),
                        ),
                        stage2_instruction(
                            {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [99]},
                            prompt.get("evidence_bundle"),
                        ),
                    ]
                },
                "partial",
                "fake",
                None,
            )
        raise ModelCallError("authentication failed", transient=False)


class InvalidThenLegalClient(LegalSpaceFakeClient):
    def complete_json(self, **kwargs: Any) -> ModelResult:
        prompt = json.loads(kwargs["user_prompt"])
        with self.lock:
            self.calls += 1
            current_call = self.calls
        if current_call == 1:
            raise ModelCallError(
                "invalid JSON", transient=False, code="MODEL_RESPONSE_INVALID"
            )
        return ModelResult(
            {"instructions": [
                stage2_instruction(
                    {"type": "C_TERMINAL_AMIDATION"}, prompt.get("evidence_bundle")
                )
            ]},
            "valid-after-retry",
            "fake",
            None,
        )


class GenerationPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = GenerationRuleValidator()
        self.config = GenerationConfig(api_key="fake")

    def test_deterministic_stage1_covers_target_fairly(self) -> None:
        request = {
            "parent_sequence": "ACKLMAECK",
            "allowed_modifications": list(self.validator.modification_types),
            "candidate_budget": 25,
            "design_objective": DESIGN_OBJECTIVE,
        }
        context = self.validator.analyze_request(request)
        plan = deterministic_stage1_plan(context)
        validated = self.validator.validate_stage1(request, plan)
        quotas = {item["modification_type"]: item["candidate_quota"] for item in validated["tasks"]}
        self.assertEqual(sum(quotas.values()), 25)
        self.assertEqual(quotas["C_TERMINAL_AMIDATION"], 1)
        self.assertEqual(quotas["N_TERMINAL_ACETYLATION"], 1)
        self.assertEqual(quotas["HEAD_TO_TAIL_CYCLIZATION"], 1)
        self.assertGreater(quotas["LIPIDATION"], quotas["D_AMINO_ACID_SUBSTITUTION"])

    def test_stage1_quota_priorities_change_with_design_objective(self) -> None:
        request = {
            "parent_sequence": "ACKMAECK",
            "allowed_modifications": list(self.validator.modification_types),
            "candidate_budget": 25,
            "design_objective": {
                "target_family": "STAPHYLOCOCCACEAE",
                "relative_to": "PARENT",
                "objectives": [
                    {
                        "property": "PROTEASE_STABILITY",
                        "desired_trend": "IMPROVE",
                        "priority": 1,
                    }
                ],
            },
        }
        context = self.validator.analyze_request(request)
        quotas = {
            item["modification_type"]: item["candidate_quota"]
            for item in deterministic_stage1_plan(context)["tasks"]
        }
        self.assertGreater(quotas["D_AMINO_ACID_SUBSTITUTION"], quotas["LIPIDATION"])

    def test_all_types_generate_instruction_candidates(self) -> None:
        request = {
            "parent_sequence": "ACKLMECK",
            "allowed_modifications": list(self.validator.modification_types),
            "candidate_budget": 20,
            "design_objective": DESIGN_OBJECTIVE,
        }
        fake = LegalSpaceFakeClient()
        result = CandidateGenerator(
            self.config,
            validator=self.validator,
            model_client=fake,
            sleep_fn=lambda _: None,
        ).generate(request)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["summary"]["generated_count"], 20)
        self.assertEqual(len({item["candidate_id"] for item in result["candidates"]}), 20)
        self.assertEqual({item["operation"]["type"] for item in result["candidates"]}, set(self.validator.modification_types))
        self.assertEqual(result["design_objective"], DESIGN_OBJECTIVE)
        events = {item["operation"]["type"]: item["modification_event"] for item in result["candidates"]}
        self.assertEqual(events["LIPIDATION"]["macro_category"], "PENDANT_GROUP")
        self.assertEqual(events["D_AMINO_ACID_SUBSTITUTION"]["normalized_name"], "D_AMINO_ACID")
        self.assertEqual(events["DISULFIDE_BOND"]["structure_status"], "KNOWN_OPERATION")

    def test_default_twenty_candidate_request_completes(self) -> None:
        request = {
            "parent_sequence": "ACKMAECK",
            "allowed_modifications": list(self.validator.modification_types),
            "design_objective": DESIGN_OBJECTIVE,
        }
        result = CandidateGenerator(
            self.config,
            validator=self.validator,
            model_client=LegalSpaceFakeClient(),
            sleep_fn=lambda _: None,
        ).generate(request)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["summary"]["target_candidate_count"], 20)
        self.assertEqual(result["summary"]["generated_count"], 20)

    def test_llm_stage1_mode_calls_both_stages(self) -> None:
        fake = LegalSpaceFakeClient()
        config = GenerationConfig(api_key="fake", stage1_mode="llm")
        result = CandidateGenerator(
            config, validator=self.validator, model_client=fake, sleep_fn=lambda _: None
        ).generate(
            {
                "parent_sequence": "ACDEF",
                "allowed_modifications": ["C_TERMINAL_AMIDATION"],
                "candidate_budget": 1,
                "design_objective": DESIGN_OBJECTIVE,
            }
        )
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["summary"]["model_call_count"], 2)

    def test_semantic_partial_result_is_kept_after_later_api_failure(self) -> None:
        result = CandidateGenerator(
            self.config,
            validator=self.validator,
            model_client=PartialThenFailureClient(),
            sleep_fn=lambda _: None,
        ).generate(
            {
                "parent_sequence": "ACKAA",
                "allowed_modifications": ["D_AMINO_ACID_SUBSTITUTION"],
                "candidate_budget": 2,
                "design_objective": DESIGN_OBJECTIVE,
            }
        )
        self.assertEqual(result["status"], "PARTIAL_SUCCESS")
        self.assertEqual(result["summary"]["generated_count"], 1)
        self.assertEqual(result["generation_failures"][0]["missing_count"], 1)

    def test_invalid_model_response_is_retried(self) -> None:
        fake = InvalidThenLegalClient()
        result = CandidateGenerator(
            self.config,
            validator=self.validator,
            model_client=fake,
            sleep_fn=lambda _: None,
        ).generate(
            {
                "parent_sequence": "ACDEF",
                "allowed_modifications": ["C_TERMINAL_AMIDATION"],
                "candidate_budget": 1,
                "design_objective": DESIGN_OBJECTIVE,
            }
        )
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["summary"]["model_call_count"], 2)

    def test_invalid_request_never_calls_model(self) -> None:
        fake = LegalSpaceFakeClient()
        result = CandidateGenerator(
            self.config, validator=self.validator, model_client=fake
        ).generate({"parent_sequence": "abc"})
        self.assertEqual(result["status"], "INVALID_REQUEST")
        self.assertEqual(fake.calls, 0)

    def test_invalid_design_objective_returns_a_contract_error(self) -> None:
        fake = LegalSpaceFakeClient()
        objective = {
            **DESIGN_OBJECTIVE,
            "objectives": [
                DESIGN_OBJECTIVE["objectives"][0],
                {
                    **DESIGN_OBJECTIVE["objectives"][0],
                    "priority": 2,
                },
            ],
        }
        result = CandidateGenerator(
            self.config, validator=self.validator, model_client=fake
        ).generate(
            {
                "parent_sequence": "ACKMAECK",
                "candidate_budget": 14,
                "design_objective": objective,
            }
        )
        self.assertEqual(result["status"], "INVALID_REQUEST")
        self.assertEqual(result["errors"][0]["code"], "INVALID_DESIGN_OBJECTIVE")
        self.assertEqual(fake.calls, 0)

    def test_api_schemas_are_fully_inlined(self) -> None:
        schema = inline_schema_refs(ROOT / "schemas" / "stage2" / "lipidation.response.schema.json")
        self.assertNotIn('"$ref"', json.dumps(schema))
        self.assertNotIn('"$schema"', json.dumps(schema))

    def test_api_schema_is_adapted_without_weakening_local_contract(self) -> None:
        schema_path = ROOT / "schemas" / "stage2" / "lipidation.response.schema.json"
        local_schema = inline_schema_refs(schema_path)
        api_schema = load_structured_output_schema(schema_path)
        local_text = json.dumps(local_schema)
        api_text = json.dumps(api_schema)

        self.assertIn('"oneOf"', local_text)
        self.assertIn('"const"', local_text)
        self.assertNotIn('"oneOf"', api_text)
        self.assertNotIn('"const"', api_text)
        self.assertNotIn('"uniqueItems"', api_text)
        self.assertIn('"anyOf"', api_text)
        operation = api_schema["properties"]["instructions"]["items"]["properties"][
            "operation"
        ]
        self.assertEqual(operation["properties"]["type"]["type"], "string")
        self.assertEqual(operation["properties"]["type"]["enum"], ["LIPIDATION"])
        self.assertEqual(operation["properties"]["lipid_id"]["type"], "string")

    def test_unique_items_remains_in_local_schema_only(self) -> None:
        schema_path = (
            ROOT
            / "schemas"
            / "stage2"
            / "d-amino-acid-substitution.response.schema.json"
        )
        local_text = json.dumps(inline_schema_refs(schema_path))
        api_text = json.dumps(load_structured_output_schema(schema_path))
        self.assertIn('"uniqueItems"', local_text)
        self.assertNotIn('"uniqueItems"', api_text)

    def test_long_sequence_prompts_do_not_enumerate_combinatorial_pairs(self) -> None:
        request = {
            "parent_sequence": "C" * 100,
            "allowed_modifications": [
                "D_AMINO_ACID_SUBSTITUTION",
                "DISULFIDE_BOND",
            ],
            "candidate_budget": 2,
            "design_objective": DESIGN_OBJECTIVE,
        }
        context = self.validator.analyze_request(request)
        for modification_type in request["allowed_modifications"]:
            prompt = build_stage2_prompt(
                parent_sequence=request["parent_sequence"],
                modification_type=modification_type,
                requested_count=1,
                legal_space=context["applicable_modifications"][modification_type],
                design_objective=request["design_objective"],
                accepted=[],
            )
            with self.subTest(modification_type=modification_type):
                self.assertNotIn("legal_position_pairs", prompt)
                self.assertNotIn("legal_cysteine_pairs", prompt)
                self.assertLess(len(prompt), 2500)

    def test_both_stage_prompts_receive_the_design_objective(self) -> None:
        request = {
            "parent_sequence": "ACKMAECK",
            "candidate_budget": 20,
            "design_objective": DESIGN_OBJECTIVE,
        }
        context = self.validator.analyze_request(request)
        stage1 = json.loads(build_stage1_prompt(context))
        stage2 = json.loads(
            build_stage2_prompt(
                parent_sequence=request["parent_sequence"],
                modification_type="LIPIDATION",
                requested_count=1,
                legal_space=context["applicable_modifications"]["LIPIDATION"],
                design_objective=context["normalized_request"]["design_objective"],
                accepted=[],
            )
        )
        self.assertEqual(stage1["design_objective"], DESIGN_OBJECTIVE)
        self.assertEqual(stage2["design_objective"], DESIGN_OBJECTIVE)
        lipid_stage1 = next(
            item for item in stage1["applicable_modifications"] if item["modification_type"] == "LIPIDATION"
        )
        self.assertEqual(lipid_stage1["macro_category"], "PENDANT_GROUP")
        self.assertEqual(
            stage2["modification_event_context"]["normalized_name"], "LIPIDATION"
        )
        scores = {
            item["modification_type"]: item["objective_relevance_score"]
            for item in stage1["applicable_modifications"]
        }
        self.assertGreater(scores["LIPIDATION"], scores["D_AMINO_ACID_SUBSTITUTION"])

    def test_standard_library_client_supports_both_api_payloads(self) -> None:
        cases = {
            "chat_completions": {
                "body": {
                    "id": "chat-1",
                    "model": "gpt-5.6-sol",
                    "choices": [
                        {"message": {"content": '{"instructions":[]}', "refusal": None}}
                    ],
                },
                "path": "/chat/completions",
            },
            "responses": {
                "body": {
                    "id": "response-1",
                    "model": "gpt-5.6-sol",
                    "output": [
                        {
                            "content": [
                                {"type": "output_text", "text": '{"instructions":[]}' }
                            ]
                        }
                    ],
                },
                "path": "/responses",
            },
        }
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["instructions"],
            "properties": {"instructions": {"type": "array"}},
        }
        for api_mode, case in cases.items():
            with self.subTest(api_mode=api_mode):
                config = GenerationConfig(
                    api_key="fake", base_url="https://gateway.example/v1", api_mode=api_mode
                )
                client = OpenAIModelClient(config)
                client._client = None
                response = MagicMock()
                response.__enter__.return_value.read.return_value = json.dumps(
                    case["body"]
                ).encode("utf-8")
                with patch("generation.model_client.urllib.request.urlopen", return_value=response) as call:
                    result = client.complete_json(
                        system_prompt="system",
                        user_prompt="user",
                        schema=schema,
                        schema_name="test_schema",
                    )
                request = call.call_args.args[0]
                payload = json.loads(request.data)
                self.assertTrue(request.full_url.endswith(case["path"]))
                self.assertEqual(payload["model"], "gpt-5.6-sol")
                self.assertEqual(result.payload, {"instructions": []})

    def test_display_renderer(self) -> None:
        self.assertEqual(
            render_display_sequence(
                "ACKAA", {"type": "D_AMINO_ACID_SUBSTITUTION", "positions": [2, 4]}
            ),
            "A[D-C2]K[D-A4]A",
        )
        self.assertEqual(
            render_display_sequence(
                "ACKAA",
                {
                    "type": "LIPIDATION",
                    "attachment_site": {"kind": "LYS_SIDECHAIN", "position": 3},
                    "lipid_id": "OCTANOYL_C8",
                },
            ),
            "ACKAA{OCTANOYL_C8@K3}",
        )
        self.assertEqual(
            render_display_sequence(
                "AKAAA", {"type": "N_METHYLATION", "position": 2}
            ),
            "A[NMe-K2]AAA",
        )
        self.assertEqual(
            render_display_sequence("AKAAA", {"type": "D_ORNITHINE", "position": 2}),
            "A[D-Orn-K2]AAA",
        )


if __name__ == "__main__":
    unittest.main()
