from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from single_agent.merge_c7_neutral_repeats import merge


class MergeC7NeutralRepeatsTests(unittest.TestCase):
    def test_complete_coverage_keeps_neutral_case_separate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            paths = [Path(temp) / f"source-{i}.json" for i in range(3)]
            old = {"runs_available": 24, "required_runs": 24,
                   "excluded_cases": ["C7"], "variance": []}
            runs = [{"case_id": f"C{i}", "seed": seed, "status": "analyzed",
                     "objective_direction": "improve"}
                    for i in (2, 3, 4, 5, 6, 8, 9, 10) for seed in (42, 43, 44)]
            c7 = {"status": "complete", "runs_analyzed": 3,
                  "per_seed": [{"seed": seed, "status": "analyzed",
                                "task_objective_direction": "neutral", "passed_gate_count": 20}
                               for seed in (42, 43, 44)],
                  "across_seeds": {"candidate_count": {"mean": 70, "sample_sd": 5},
                                   "passed_gate_count": {"mean": 20, "sample_sd": 2}}}
            for path, payload in zip(paths, (old, runs, c7)):
                path.write_text(json.dumps(payload), encoding="utf-8")
            result = merge(*paths)
            self.assertEqual(result["runs_available"], 27)
            self.assertEqual(result["source_protocols"][1]["objective"], "neutral")
            self.assertEqual(result["c7_neutral_gate_per_100_slots"]["mean"], .2)
            c7["per_seed"][0]["task_objective_direction"] = "worsen"
            paths[2].write_text(json.dumps(c7), encoding="utf-8")
            with self.assertRaises(ValueError):
                merge(*paths)
