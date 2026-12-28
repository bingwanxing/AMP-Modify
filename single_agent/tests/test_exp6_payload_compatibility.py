from __future__ import annotations

import unittest

from single_agent.reasoner import normalize_planner_aliases


class PlannerPayloadCompatibilityTests(unittest.TestCase):
    def test_moves_nested_hypothesis_and_rationale_alias(self) -> None:
        payload = {
            "new_hypothesis": None,
            "hypothesis_update": {
                "kind": "CREATE",
                "hypothesis_id": None,
                "new_hypothesis": "Evidence-backed hypothesis",
                "reason": "Evidence supports this hypothesis",
                "requested_status": None,
            },
        }

        normalized, changes = normalize_planner_aliases(payload)

        self.assertEqual(normalized["new_hypothesis"], "Evidence-backed hypothesis")
        self.assertEqual(
            normalized["hypothesis_update"]["rationale"],
            "Evidence supports this hypothesis",
        )
        self.assertNotIn("new_hypothesis", normalized["hypothesis_update"])
        self.assertNotIn("reason", normalized["hypothesis_update"])
        self.assertEqual(len(changes), 2)
        self.assertIn("new_hypothesis", payload["hypothesis_update"])

    def test_preserves_unknown_fields_for_strict_rejection(self) -> None:
        payload = {
            "hypothesis_update": {
                "kind": "NONE",
                "hypothesis_id": None,
                "rational": "No update",
                "preferred_macro": "NONE",
                "requested_status": None,
            },
        }

        normalized, changes = normalize_planner_aliases(payload)

        self.assertEqual(normalized["hypothesis_update"]["rationale"], "No update")
        self.assertEqual(normalized["hypothesis_update"]["preferred_macro"], "NONE")
        self.assertNotIn("rational", normalized["hypothesis_update"])
        self.assertEqual(changes, ("hypothesis_update.rational->rationale",))

    def test_leaves_conflicting_hypothesis_values_untouched(self) -> None:
        payload = {
            "new_hypothesis": "Top-level value",
            "hypothesis_update": {
                "kind": "CREATE",
                "new_hypothesis": "Different nested value",
            },
        }

        normalized, changes = normalize_planner_aliases(payload)

        self.assertEqual(normalized, payload)
        self.assertEqual(changes, ())

    def test_does_not_guess_between_conflicting_rationale_aliases(self) -> None:
        payload = {
            "hypothesis_update": {
                "kind": "NONE",
                "reason": "First explanation",
                "rational": "Different explanation",
            },
        }

        normalized, changes = normalize_planner_aliases(payload)

        self.assertEqual(normalized["hypothesis_update"], payload["hypothesis_update"])
        self.assertEqual(changes, ())

    def test_moves_status_spelling_alias_but_preserves_conflicts(self) -> None:
        payload = {"hypothesis_update": {"requested_status": "supported", "rated_status": None}}
        normalized, changes = normalize_planner_aliases(payload)
        self.assertEqual(normalized["hypothesis_update"]["requested_status"], "supported")
        self.assertNotIn("rated_status", normalized["hypothesis_update"])
        self.assertEqual(changes, ("removed_redundant_hypothesis_update.rated_status",))

        missing = {"hypothesis_update": {"rated_status": "supported"}}
        moved, changes = normalize_planner_aliases(missing)
        self.assertEqual(moved["hypothesis_update"]["requested_status"], "supported")
        self.assertEqual(changes, ("hypothesis_update.rated_status->requested_status",))

        conflicting = {"hypothesis_update": {"requested_status": "active", "rated_status": "supported"}}
        unchanged, changes = normalize_planner_aliases(conflicting)
        self.assertEqual(unchanged, conflicting)
        self.assertEqual(changes, ())

        version_one, changes = normalize_planner_aliases(
            payload, rated_status_alias=False,
        )
        self.assertEqual(version_one, payload)
        self.assertEqual(changes, ())


if __name__ == "__main__":
    unittest.main()
