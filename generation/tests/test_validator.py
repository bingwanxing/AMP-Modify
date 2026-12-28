from __future__ import annotations

import json
import unittest

from generation.validator import (
    ContractError,
    GenerationRuleValidator,
    LocalSchemaValidator,
    ROOT,
    STAGE2_SCHEMAS,
)


EXAMPLES = ROOT / "examples"


def load_example(name: str):
    with (EXAMPLES / name).open(encoding="utf-8") as handle:
        return json.load(handle)


class GenerationValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validator = GenerationRuleValidator()
        cls.request = load_example("request.all-types.json")

    def test_registry_is_valid_and_versioned(self) -> None:
        self.assertEqual(self.validator.registry["rule_version"], "1.4.0")
        self.assertEqual(
            self.validator.registry["combination"],
            {
                "default_max_operations_per_candidate": 4,
                "hard_max_operations_per_candidate": 8,
                "default_max_candidates_per_parent_per_level": 100,
            },
        )
        self.assertTrue(
            all(
                "max_instances_per_candidate" in rule
                for rule in self.validator.registry["modifications"].values()
            )
        )
        self.assertEqual(len(self.validator.modification_types), 20)

    def test_request_analysis_finds_all_twenty_types(self) -> None:
        context = self.validator.analyze_request(self.request)
        self.assertEqual(set(context["applicable_modifications"]), set(self.validator.modification_types))
        self.assertEqual(context["target_candidate_count"], 20)
        self.assertFalse(context["space_exhausted"])
        self.assertEqual(
            context["applicable_modifications"]["DISULFIDE_BOND"]["legal_cysteine_pairs"],
            [[2, 7]],
        )
        self.assertEqual(
            context["applicable_modifications"]["N_METHYLATION"]["legal_positions"],
            [2, 3, 4, 5, 6, 7, 8],
        )
        self.assertEqual(
            context["applicable_modifications"]["ORNITHINE"]["legal_positions"],
            [3, 8],
        )
        self.assertEqual(
            context["applicable_modifications"]["NORLEUCINE"]["legal_positions"],
            [5],
        )
        self.assertEqual(
            context["normalized_request"]["design_objective"]["target_family"],
            "STAPHYLOCOCCACEAE",
        )

    def test_request_rejects_missing_design_objective(self) -> None:
        with self.assertRaises(ContractError) as caught:
            self.validator.analyze_request({"parent_sequence": "ACKAAECK"})
        self.assertEqual(caught.exception.code, "SCHEMA_VALIDATION_FAILED")

    def test_request_rejects_duplicate_objective_properties(self) -> None:
        request = load_example("request.all-types.json")
        request["design_objective"]["objectives"][1] = {
            "property": "ANTIMICROBIAL_ACTIVITY",
            "desired_trend": "PRESERVE_OR_IMPROVE",
            "priority": 2,
        }
        with self.assertRaises(ContractError) as caught:
            self.validator.analyze_request(request)
        self.assertEqual(caught.exception.code, "INVALID_DESIGN_OBJECTIVE")

    def test_request_rejects_non_contiguous_objective_priorities(self) -> None:
        request = load_example("request.all-types.json")
        request["design_objective"]["objectives"][1]["priority"] = 3
        with self.assertRaises(ContractError) as caught:
            self.validator.analyze_request(request)
        self.assertEqual(caught.exception.code, "INVALID_DESIGN_OBJECTIVE")

    def test_request_rejects_protected_position_past_sequence(self) -> None:
        request = {"parent_sequence": "ACKAAECK", "protected_positions": [9]}
        with self.assertRaises(ContractError) as caught:
            self.validator.analyze_request(request)
        self.assertEqual(caught.exception.code, "INVALID_PROTECTED_POSITION")

    def test_request_rejects_lowercase_sequence(self) -> None:
        with self.assertRaises(ContractError) as caught:
            self.validator.analyze_request({"parent_sequence": "AckaaecK"})
        self.assertEqual(caught.exception.code, "INVALID_SEQUENCE_CHARACTER")

    def test_request_rejects_empty_allowlist(self) -> None:
        with self.assertRaises(ContractError) as caught:
            self.validator.analyze_request(
                {"parent_sequence": "ACKAAECK", "allowed_modifications": []}
            )
        self.assertEqual(caught.exception.code, "EMPTY_ALLOWED_MODIFICATIONS")

    def test_macro_category_allowlist_expands_to_supported_subtypes(self) -> None:
        request = {
            "parent_sequence": "ACKAAECK",
            "allowed_modification_categories": ["PENDANT_GROUP"],
            "candidate_budget": 4,
            "design_objective": self.request["design_objective"],
        }
        context = self.validator.analyze_request(request)
        self.assertEqual(
            list(context["applicable_modifications"]),
            ["LIPIDATION", "PEGYLATION", "GLYCOSYLATION", "BRANCHED_LIPIDATION"],
        )
        self.assertEqual(
            context["normalized_request"]["allowed_modification_categories"],
            ["PENDANT_GROUP"],
        )

    def test_macro_category_allowlist_rejects_mismatched_explicit_type(self) -> None:
        request = {
            "parent_sequence": "ACKAAECK",
            "allowed_modifications": ["LIPIDATION", "N_METHYLATION"],
            "allowed_modification_categories": ["PENDANT_GROUP"],
            "candidate_budget": 1,
            "design_objective": self.request["design_objective"],
        }
        with self.assertRaises(ContractError) as caught:
            self.validator.analyze_request(request)
        self.assertEqual(caught.exception.code, "MODIFICATION_CATEGORY_MISMATCH")

    def test_request_rejects_unknown_modification_type(self) -> None:
        with self.assertRaises(ContractError) as caught:
            self.validator.analyze_request(
                {"parent_sequence": "ACKAAECK", "allowed_modifications": ["UNKNOWN"]}
            )
        self.assertEqual(caught.exception.code, "UNKNOWN_MODIFICATION_TYPE")

    def test_request_rejects_invalid_candidate_budget(self) -> None:
        with self.assertRaises(ContractError) as caught:
            self.validator.analyze_request(
                {"parent_sequence": "ACKAAECK", "candidate_budget": 51}
            )
        self.assertEqual(caught.exception.code, "INVALID_CANDIDATE_BUDGET")

    def test_stage1_accepts_exact_coverage_and_target_quota(self) -> None:
        result = self.validator.validate_stage1(
            self.request, load_example("stage1.valid.json")
        )
        self.assertTrue(result["valid"])
        self.assertEqual(sum(task["candidate_quota"] for task in result["tasks"]), 20)

    def test_stage1_rejects_missing_type(self) -> None:
        response = load_example("stage1.valid.json")
        response["tasks"].pop()
        with self.assertRaises(ContractError) as caught:
            self.validator.validate_stage1(self.request, response)
        self.assertEqual(caught.exception.code, "RULE_VALIDATION_FAILED")

    def test_d_aa_normalizes_positions_and_covers_single_double(self) -> None:
        result = self.validator.validate_stage2(
            self.request,
            "D_AMINO_ACID_SUBSTITUTION",
            2,
            load_example("stage2.d-aa.valid.json"),
        )
        self.assertTrue(result["valid"])
        self.assertEqual(result["accepted"][1]["operation"]["positions"], [2, 6])

    def test_d_aa_rejects_protected_position(self) -> None:
        response = {
            "instructions": [
                {
                    "operation": {
                        "type": "D_AMINO_ACID_SUBSTITUTION",
                        "positions": [1],
                    },
                    "supporting_evidence_ids": [],
                    "selection_basis": "RULES_ONLY_NO_EVIDENCE"
                }
            ]
        }
        result = self.validator.validate_stage2(
            self.request, "D_AMINO_ACID_SUBSTITUTION", 1, response
        )
        self.assertFalse(result["valid"])
        self.assertEqual(result["missing_count"], 1)
        self.assertEqual(len(result["rejected"]), 1)

    def test_lipidation_requires_real_lys_sidechain(self) -> None:
        response = load_example("stage2.lipidation.valid.json")
        response["instructions"][1]["operation"]["attachment_site"]["position"] = 5
        result = self.validator.validate_stage2(self.request, "LIPIDATION", 2, response)
        self.assertFalse(result["valid"])
        self.assertEqual(len(result["accepted"]), 1)

    def test_disulfide_normalizes_and_validates_cys_pair(self) -> None:
        result = self.validator.validate_stage2(
            self.request,
            "DISULFIDE_BOND",
            1,
            load_example("stage2.disulfide.valid.json"),
        )
        self.assertTrue(result["valid"])
        self.assertEqual(result["accepted"][0]["operation"]["cysteine_positions"], [2, 7])

    def test_disulfide_rejects_non_cys_endpoint(self) -> None:
        response = load_example("stage2.disulfide.valid.json")
        response["instructions"][0]["operation"]["cysteine_positions"] = [2, 6]
        result = self.validator.validate_stage2(self.request, "DISULFIDE_BOND", 1, response)
        self.assertFalse(result["valid"])
        self.assertEqual(result["missing_count"], 1)

    def test_lactam_accepts_k_e_pair_with_span_three(self) -> None:
        result = self.validator.validate_stage2(
            self.request,
            "LACTAM_BRIDGE",
            1,
            load_example("stage2.lactam.valid.json"),
        )
        self.assertTrue(result["valid"])

    def test_lactam_rejects_span_two(self) -> None:
        response = load_example("stage2.lactam.valid.json")
        response["instructions"][0]["operation"]["amine_position"] = 8
        result = self.validator.validate_stage2(self.request, "LACTAM_BRIDGE", 1, response)
        self.assertFalse(result["valid"])

    def test_n_methylation_excludes_n_terminus_proline_and_protected_positions(self) -> None:
        request = {
            **self.request,
            "parent_sequence": "APKMAECK",
            "protected_positions": [4],
            "allowed_modifications": ["N_METHYLATION"],
            "candidate_budget": 1,
        }
        context = self.validator.analyze_request(request)
        self.assertEqual(
            context["applicable_modifications"]["N_METHYLATION"]["legal_positions"],
            [3, 5, 6, 7, 8],
        )

    def test_noncanonical_residue_replacements_use_conservative_parent_residues(self) -> None:
        self.assertEqual(
            self.validator.normalize_operation(
                "AKAMA", {"type": "ORNITHINE", "position": 2}
            ),
            {"type": "ORNITHINE", "position": 2},
        )
        self.assertEqual(
            self.validator.normalize_operation(
                "AKAMA", {"type": "NORLEUCINE", "position": 4}
            ),
            {"type": "NORLEUCINE", "position": 4},
        )
        with self.assertRaises(ContractError):
            self.validator.normalize_operation(
                "AKAMA", {"type": "ORNITHINE", "position": 4}
            )
        with self.assertRaises(ContractError):
            self.validator.normalize_operation(
                "AKAMA", {"type": "NORLEUCINE", "position": 2}
            )

    def test_all_stage2_schema_refs_resolve(self) -> None:
        examples = {
            "C_TERMINAL_AMIDATION": {
                "instructions": [{"operation": {"type": "C_TERMINAL_AMIDATION"}}]
            },
            "N_TERMINAL_ACETYLATION": {
                "instructions": [{"operation": {"type": "N_TERMINAL_ACETYLATION"}}]
            },
            "D_AMINO_ACID_SUBSTITUTION": load_example("stage2.d-aa.valid.json"),
            "LIPIDATION": load_example("stage2.lipidation.valid.json"),
            "DISULFIDE_BOND": load_example("stage2.disulfide.valid.json"),
            "HEAD_TO_TAIL_CYCLIZATION": {
                "instructions": [{"operation": {"type": "HEAD_TO_TAIL_CYCLIZATION"}}]
            },
            "LACTAM_BRIDGE": load_example("stage2.lactam.valid.json"),
            "N_METHYLATION": {
                "instructions": [
                    {"operation": {"type": "N_METHYLATION", "position": 2}}
                ]
            },
            "ORNITHINE": {
                "instructions": [{"operation": {"type": "ORNITHINE", "position": 3}}]
            },
            "D_ORNITHINE": {
                "instructions": [{"operation": {"type": "D_ORNITHINE", "position": 3}}]
            },
            "DIAMINOBUTYRIC_ACID": {
                "instructions": [
                    {"operation": {"type": "DIAMINOBUTYRIC_ACID", "position": 3}}
                ]
            },
            "D_DIAMINOBUTYRIC_ACID": {
                "instructions": [
                    {
                        "operation": {
                            "type": "D_DIAMINOBUTYRIC_ACID",
                            "position": 3,
                        }
                    }
                ]
            },
            "DIAMINOPROPIONIC_ACID": {
                "instructions": [
                    {
                        "operation": {
                            "type": "DIAMINOPROPIONIC_ACID",
                            "position": 3,
                        }
                    }
                ]
            },
            "NORLEUCINE": {
                "instructions": [{"operation": {"type": "NORLEUCINE", "position": 4}}]
            },
            "HYDROCARBON_STAPLE": {
                "instructions": [{"operation": {
                    "type": "HYDROCARBON_STAPLE",
                    "positions": [1, 5],
                    "staple_id": "S5_I_I4",
                }}]
            },
            "NONCANONICAL_RESIDUE_SUBSTITUTION": {
                "instructions": [{"operation": {
                    "type": "NONCANONICAL_RESIDUE_SUBSTITUTION",
                    "position": 4,
                    "residue_id": "AHX",
                }}]
            },
            "PEGYLATION": {
                "instructions": [{"operation": {
                    "type": "PEGYLATION",
                    "attachment_site": {"kind": "N_TERMINUS"},
                    "peg_id": "MPEG6_ACETYL",
                }}]
            },
            "GLYCOSYLATION": {
                "instructions": [{"operation": {
                    "type": "GLYCOSYLATION",
                    "glycan_id": "N_TERMINAL_THR_O_GLCNAC",
                }}]
            },
            "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION": {
                "instructions": [{"operation": {
                    "type": "GLUTAMATE_SIDECHAIN_TO_N_TERMINUS_CYCLIZATION",
                    "template_id": "C_TERMINAL_GLU_SIDECHAIN_TO_N_TERMINUS",
                }}]
            },
            "BRANCHED_LIPIDATION": {
                "instructions": [{"operation": {
                    "type": "BRANCHED_LIPIDATION",
                    "attachment_site": {"kind": "N_TERMINUS"},
                    "scaffold_id": "LYS_BIS_ACYL",
                    "lipid_id": "OCTANOYL_C8",
                }}]
            },
        }
        schema_validator = LocalSchemaValidator()
        for modification_type, instance in examples.items():
            for instruction in instance["instructions"]:
                instruction.setdefault("supporting_evidence_ids", [])
                instruction.setdefault("selection_basis", "RULES_ONLY_NO_EVIDENCE")
            with self.subTest(modification_type=modification_type):
                self.assertEqual(
                    schema_validator.validate(instance, STAGE2_SCHEMAS[modification_type]), []
                )

    def test_operation_union_rejects_extra_field(self) -> None:
        operation = {"type": "C_TERMINAL_AMIDATION", "reason": "extra"}
        issues = LocalSchemaValidator().validate(
            operation, ROOT / "schemas" / "operation.schema.json"
        )
        self.assertTrue(issues)

    def test_generation_response_schema_resolves_operation_union(self) -> None:
        digest_a = "a" * 64
        digest_b = "b" * 64
        response = {
            "status": "SUCCESS",
            "request_id": "request-1",
            "parent_sequence": "ACKAAECK",
            "schema_version": "1.0",
            "rule_version": "1.0.0",
            "summary": {
                "candidate_budget": 20,
                "generated_count": 1,
                "applicable_modification_count": 7,
                "space_exhausted": False,
            },
            "candidates": [
                {
                    "candidate_id": digest_a,
                    "operation": {"type": "C_TERMINAL_AMIDATION"},
                    "display_sequence": "ACKAAECK-NH2",
                    "isomeric_smiles": "C",
                    "structure_key": digest_b,
                }
            ],
            "generation_failures": [],
        }
        issues = LocalSchemaValidator().validate(
            response, ROOT / "schemas" / "generation-response.schema.json"
        )
        self.assertEqual(issues, [])


if __name__ == "__main__":
    unittest.main()
