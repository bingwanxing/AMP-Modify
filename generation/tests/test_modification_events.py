from __future__ import annotations

import unittest

from generation.modification_events import modification_event_from_operation


class ModificationEventTests(unittest.TestCase):
    def test_lipidation_event_uses_site_specific_scope(self) -> None:
        event = modification_event_from_operation(
            {
                "type": "LIPIDATION",
                "attachment_site": {"kind": "N_TERMINUS"},
                "lipid_id": "OCTANOYL_C8",
            }
        )
        self.assertEqual(event["macro_category"], "PENDANT_GROUP")
        self.assertEqual(event["position_scope"], "N_TERMINUS")
        self.assertEqual(event["subtype_status"], "SELECTED")
        self.assertIsNone(event["custom_spec"])

    def test_topology_event_keeps_unknown_extension_slots_explicit(self) -> None:
        event = modification_event_from_operation(
            {"type": "HEAD_TO_TAIL_CYCLIZATION"}
        )
        self.assertEqual(event["macro_category"], "TOPOLOGY")
        self.assertEqual(event["position_scope"], "MULTI_SITE")
        self.assertEqual(event["changes"], ["topology"])
        self.assertEqual(event["structure_status"], "KNOWN_OPERATION")

    def test_executable_custom_topology_has_a_structured_custom_spec(self) -> None:
        event = modification_event_from_operation(
            {
                "type": "HYDROCARBON_STAPLE",
                "positions": [1, 5],
                "staple_id": "S5_I_I4",
            }
        )
        self.assertEqual(event["subtype_status"], "CUSTOM")
        self.assertEqual(event["custom_spec"]["kind"], "CUSTOM_TOPOLOGY")
        self.assertEqual(event["positions"], [1, 5])


if __name__ == "__main__":
    unittest.main()
