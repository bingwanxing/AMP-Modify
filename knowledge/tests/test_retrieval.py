from __future__ import annotations

import unittest

from knowledge.features import calculate_operation_features, sequence_features
from knowledge.leakage import clustered_leakage_matches
from knowledge.retrieval import MatchedPairRetriever
from knowledge.similarity import global_alignment, is_near_duplicate


def card(index: int, label: str, parent: str, target: str = "STAPHYLOCOCCACEAE"):
    evidence_id = f"EV_{index:024x}"
    return {
        "evidence_id": evidence_id,
        "chemical_pair_id": f"PAIR_{index:032x}",
        "parent_sequence": parent,
        "operation": {"type": "C_TERMINAL_AMIDATION"},
        "modification_type": "C_TERMINAL_AMIDATION",
        "target_family": target,
        "effect": {
            "label": label,
            "median_delta_log2_mic": -2.0 if label == "IMPROVE" else 0.0 if label == "NEUTRAL" else 2.0,
            "minimum_delta_log2_mic": -2.0 if label == "IMPROVE" else 0.0 if label == "NEUTRAL" else 2.0,
            "maximum_delta_log2_mic": -2.0 if label == "IMPROVE" else 0.0 if label == "NEUTRAL" else 2.0,
            "observation_count": 1,
            "direction_consistency": 1.0,
        },
        "evidence_quality": {
            "pair_quality": "A",
            "confidence": "HIGH",
            "assay_comparability": "EXACT",
        },
        "provenance": {
            "source_collection": "dbaasp",
            "source_reference_id": f"source-{index // 2}",
            "evaluation_role": "training_retrieval",
            "knowledge_version": "test-1.0.0",
        },
        "limitations": [],
    }


class FakeStore:
    knowledge_version = "test-1.0.0"

    def __init__(self):
        self.values = [
            card(1, "IMPROVE", "ACKAA"), card(2, "IMPROVE", "ACKAK"),
            card(3, "IMPROVE", "ACKAR"), card(4, "NEUTRAL", "ACAAA"),
            card(5, "NEUTRAL", "AKAAA"), card(6, "WORSEN", "ARKAA"),
            card(7, "WORSEN", "AAKAA"),
        ]

    def cards(self, modification_type):
        return self.values if modification_type == "C_TERMINAL_AMIDATION" else []

    def prior_rows(self, modification_type):
        return [
            {
                "target_family": item["target_family"],
                "dominant_effect_label": item["effect"]["label"],
                "median_delta_log2_mic": item["effect"]["median_delta_log2_mic"],
                "observation_count": 1,
                "direction_consistency": 1.0,
            }
            for item in self.cards(modification_type)
        ]


class SimilarityFeatureRetrievalTests(unittest.TestCase):
    def test_global_alignment_identity_and_coverage(self):
        exact = global_alignment("ACKAA", "ACKAA")
        self.assertEqual((exact.identity, exact.coverage), (1.0, 1.0))
        near = global_alignment("FFFFLRRIF", "FFFLRRIF")
        self.assertGreaterEqual(near.identity, 0.8)
        self.assertGreaterEqual(near.coverage, 0.8)
        self.assertTrue(is_near_duplicate("FFFFLRRIF", "FFFLRRIF"))

    def test_sequence_and_operation_features_are_versioned(self):
        sequence = sequence_features("ACKAA")
        operation = calculate_operation_features("ACKAA", {"type": "C_TERMINAL_AMIDATION"})
        self.assertEqual(sequence["feature_version"], "1.0.0")
        self.assertEqual(operation["delta"]["estimated_net_charge_ph7"], 1.0)

    def test_bundle_is_deterministic_and_outcome_balanced(self):
        retriever = MatchedPairRetriever(FakeStore())
        query = {
            "parent_sequence": "ACKAA",
            "modification_type": "C_TERMINAL_AMIDATION",
            "target_family": "STAPHYLOCOCCACEAE",
            "target_species": None,
            "assay_context": None,
            "legal_space": {"unique_space_size": 1, "legal_options": [{}]},
            "objectives": [],
            "exclude_evidence_ids": [],
            "knowledge_version": "test-1.0.0",
        }
        first = retriever.build_bundle(query)
        second = retriever.build_bundle(query)
        self.assertEqual(first, second)
        self.assertEqual(first["retrieval_config"]["version"], "1.0.0")
        self.assertEqual(first["modification_prior"]["quality_counts"], {"A": 7})
        self.assertEqual(len(first["examples"]), 6)
        counts = {}
        for item in first["examples"]:
            counts[item["observed_effect"]] = counts.get(item["observed_effect"], 0) + 1
        self.assertEqual(counts, {"IMPROVE": 2, "NEUTRAL": 2, "WORSEN": 2})

    def test_no_evidence_is_explicit(self):
        retriever = MatchedPairRetriever(FakeStore())
        query = {
            "parent_sequence": "ACKAA",
            "modification_type": "NORLEUCINE",
            "target_family": "STAPHYLOCOCCACEAE",
            "target_species": None,
            "assay_context": None,
            "legal_space": {},
            "objectives": [],
            "exclude_evidence_ids": [],
            "knowledge_version": "test-1.0.0",
        }
        self.assertEqual(retriever.build_bundle(query)["coverage"]["status"], "NO_MATCHED_EVIDENCE")

    def test_leakage_embargo_is_transitive_across_connected_component(self):
        direct_train = "AAAAAAAACC"
        transitive_train = "AAAAAAAAAA"
        heldout = "AAAAAACCCC"
        matches, _, cluster_stats = clustered_leakage_matches(
            {direct_train, transitive_train}, {heldout}
        )

        self.assertEqual(matches[direct_train][0]["kind"], "NEAR_DUPLICATE_PARENT")
        self.assertEqual(
            matches[transitive_train][0]["kind"], "NEAR_DUPLICATE_CLUSTER_TRANSITIVE"
        )
        self.assertEqual(cluster_stats["mixed_split_component_count"], 1)
        self.assertEqual(cluster_stats["transitive_embargoed_training_sequence_count"], 1)


if __name__ == "__main__":
    unittest.main()
