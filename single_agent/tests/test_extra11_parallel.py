from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.extra11.run import (
    BUDGET, SEEDS, failure_type, make_initial_state, next_parallelism,
    parent_only_inputs, read_json, run_batch, write_json,
)


class Extra11InputTests(unittest.TestCase):
    def test_parent_allowlist_removes_gold_and_preserves_termini(self):
        raw = {
            "cases": [{
                "case_id": f"X{i}", "name": "SECRET_MODIFIED_NAME", "doi": "10.example/test",
                "literature_label": "SECRET_LABEL", "primary_organism_head": "Enterobacteriaceae",
                "scoring_input": {
                    "parent": {"seq": "KWLKKLAGVAKAL", "amide": True, "acyl": "Ac"},
                    "modified": {"seq": "SECRET_GOLD_SEQUENCE"},
                },
            } for i in range(11)],
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "panel.json"
            write_json(path, raw)
            inputs = parent_only_inputs(path)
        text = json.dumps(inputs)
        self.assertNotIn("SECRET", text)
        state = make_initial_state(inputs["cases"][0])
        self.assertEqual(state.task.objective.direction.value, "improve")
        self.assertEqual(state.task.hard_constraints.max_edits, 2)
        self.assertEqual(state.task.parent_chemical_context.reconstruction_operations, (
            {"type": "C_TERMINAL_AMIDATION"}, {"type": "N_TERMINAL_ACETYLATION"},
        ))
        self.assertFalse(state.hypotheses)
        self.assertFalse(state.candidates.candidates)
        self.assertEqual(state.search.budget.tool_calls_remaining, 150)

    def test_proxy_is_identified_without_using_modified_inputs(self):
        raw = {"cases": [{
            "case_id": f"X{i}", "doi": "10.example/test",
            "primary_organism_head": "Enterobacteriaceae",
            "scoring_input": {"parent": {"seq": "KWLKKLAGVAKAL", "no_smiles": i == 6}},
        } for i in range(11)]}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "panel.json"
            write_json(path, raw)
            inputs = parent_only_inputs(path)
        proxies = [case["case_id"] for case in inputs["cases"] if case["parent_fidelity"] == "linear_monomer_proxy"]
        self.assertEqual(proxies, ["X6"])
        for case in inputs["cases"]:
            state = make_initial_state(case)
            self.assertEqual(len(state.task.source_sequence), state.task.hard_constraints.length_range[0])

    def test_retry_only_infrastructure_failure(self):
        for error in ["CUDA out of memory", "planner HTTP 429: rate limit", "TimeoutError: timed out"]:
            self.assertEqual(failure_type(error), "RESOURCE_OR_TRANSPORT")
        self.assertEqual(failure_type("planner HTTP 402: balance"), "CREDENTIAL_OR_CREDIT")
        self.assertEqual(failure_type("invalid hypothesis ID"), "SCIENTIFIC_OR_SCHEMA")
        limits = [11]
        while limits[-1] > 1:
            limits.append(next_parallelism(limits[-1]))
        self.assertEqual(limits, [11, 6, 3, 1])


class Extra11SchedulerTests(unittest.TestCase):
    def test_seed_barrier_and_failed_cell_resume_at_reduced_parallelism(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ids = [f"X{i}" for i in range(11)]
            write_json(root / "parent-inputs.json", {"cases": [{"case_id": case} for case in ids]})
            write_json(root / "protocol.json", {"seeds": list(SEEDS), "case_ids": ids})
            starts = []
            attempts = {}

            class Process:
                def __init__(self, cmd, **kwargs):
                    self.case = cmd[cmd.index("--case") + 1]
                    self.seed = int(cmd[cmd.index("--seed") + 1])
                    starts.append((self.seed, self.case))
                    key = self.seed, self.case
                    attempts[key] = attempts.get(key, 0) + 1
                    self.pid = len(starts)
                    self.returncode = None
                    self.failed = key == (42, "X0") and attempts[key] == 1

                def poll(self):
                    self.returncode = int(self.failed)
                    report = {
                        "status": "FAILED" if self.failed else "COMPLETED",
                        "case_id": self.case, "seed": self.seed,
                        "failure_type": "RESOURCE_OR_TRANSPORT" if self.failed else None,
                    }
                    write_json(root / f"seed{self.seed}" / self.case / "run-report.json", report)
                    return self.returncode

            with patch("experiments.extra11.run.subprocess.Popen", Process), patch("experiments.extra11.run.time.sleep"):
                run_batch(root, 11, ["cuda:0", "cuda:1"])
            self.assertEqual([case for seed, case in starts[:11]], ids)
            self.assertEqual([seed for seed, _ in starts], sorted(seed for seed, _ in starts))
            self.assertEqual(attempts[(42, "X0")], 2)
            self.assertEqual(len(starts), 34)
            scheduler = read_json(root / "scheduler.json")
            self.assertEqual(scheduler["status"], "COMPLETED")
            self.assertEqual(scheduler["parallelism"], 6)
            self.assertEqual(read_json(root / "summary.json")["status_counts"], {"COMPLETED": 33})
