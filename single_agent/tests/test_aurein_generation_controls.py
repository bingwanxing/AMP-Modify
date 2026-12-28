"""Aurein open-generation control protocol contracts."""
from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.aurein_generation.comparisons import (
    METHODS,
    control_raw_schema,
    _exact_literature_hits,
    _result_row,
    _run_phase,
    report,
    run_all,
)
from experiments.aurein_generation.run import initial_state
from generation.validator import OPERATION_SCHEMA, load_json
from single_agent.proposal_benchmark import _candidate_from_operations, _raw_response_schema
from single_agent.state import Candidate, CandidateStatus, ConstraintCheck
from single_agent.tools import ToolContext
from single_agent.ablation_benchmark import NoEvaluatorScreeningTool


class AureinControlTests(unittest.TestCase):
    def test_raw_candidates_store_the_modified_sequence(self):
        state = initial_state()
        candidate = _candidate_from_operations(
            state,
            [{"type": "CANONICAL_RESIDUE_SUBSTITUTION", "position": 4,
              "from_residue": "D", "to_residue": "A"}],
            hypothesis_id="RAW_TEST",
        )
        self.assertEqual(candidate.sequence, "GLFAIIKKIAESF")
        self.assertNotEqual(candidate.sequence, candidate.parent)

    def test_raw_schema_contains_aurein_canonical_operation(self):
        schema = control_raw_schema(2)
        operation_schema = load_json(OPERATION_SCHEMA)
        self.assertEqual(len(operation_schema["oneOf"]), 21)
        kinds = schema["properties"]["candidates"]["items"]["properties"]["operations"]["items"]["oneOf"]
        self.assertEqual(len(kinds), 21)
        self.assertTrue(any(branch["properties"]["type"]["const"] == "CANONICAL_RESIDUE_SUBSTITUTION" for branch in kinds))

    def test_no_evaluator_tool_returns_no_score_rows(self):
        class State:
            candidates = type("Candidates", (), {"candidates": ()})()
        context = type("Context", (), {"state": State(), "candidates": ()})()
        result = NoEvaluatorScreeningTool().run(context)
        self.assertEqual(result.payload["evaluations"], [])
        self.assertTrue(result.payload["feedback_suppressed"])

    def test_literature_matching_requires_sequence_and_exact_operation(self):
        candidate = Candidate(
            id="candidate", sequence="GLFAIIKKIAESF", parent="GLFDIIKKIAESF",
            edits=(), hypothesis_id="H1", rationale="test", constraint_check=ConstraintCheck(True),
            tool_predictions={}, external_evaluation=None, objective_delta=None,
            edit_distance=1, status=CandidateStatus.GENERATED,
            operations=({"type":"CANONICAL_RESIDUE_SUBSTITUTION","position":4,
                        "from_residue":"D","to_residue":"A"},),
        )
        gold = [("GLFAIIKKIAESF", [{"type":"CANONICAL_RESIDUE_SUBSTITUTION","position":4,
                                    "from_residue":"D","to_residue":"A"}])]
        self.assertEqual(_exact_literature_hits([candidate], gold), ["D4A"])
        wrong = replace(candidate, sequence="GLFDIIKKIAESF")
        self.assertEqual(_exact_literature_hits([wrong], gold), [])

    def test_report_metrics_keep_fixed_slot_denominators(self):
        candidate = Candidate(
            id="candidate", sequence="GLFAIIKKIAESF", parent="GLFDIIKKIAESF",
            edits=(), hypothesis_id="H1", rationale="test", constraint_check=ConstraintCheck(True),
            tool_predictions={}, external_evaluation=None, objective_delta=None,
            edit_distance=1, status=CandidateStatus.GENERATED,
            operations=({"type":"CANONICAL_RESIDUE_SUBSTITUTION","position":4,
                        "from_residue":"D","to_residue":"A"},),
        )
        row = _result_row("raw_llm", 42, [{"status":"VALID_UNIQUE"}], [candidate],
                          {"candidate":{"qualified":True}})
        self.assertEqual(row["unique_valid_yield_pct"], 1.0)
        self.assertEqual(row["strict_improve_yield_pct"], 1.0)
        self.assertEqual(row["improve_over_valid_pct"], 100.0)

    def test_phase_launches_all_ten_seeds_before_waiting(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            launched = []
            test = self
            class Process:
                def __init__(self, command, **kwargs):
                    self.seed = int(command[command.index("--seed") + 1])
                    self.pid = 1000 + self.seed
                    launched.append(self.seed)
                def poll(self):
                    test.assertEqual(len(launched), 10)
                    directory = output / "random" / f"seed{self.seed}"
                    (directory / "run-report.json").write_text(json.dumps({"status":"COMPLETED","seed":self.seed}))
                    return 0
            with patch("experiments.aurein_generation.comparisons.subprocess.Popen", Process):
                events = []
                _run_phase(output, "random", 10, events)
            self.assertEqual(launched, list(range(42, 52)))
            self.assertEqual(events[-1]["event"], "METHOD_COMPLETED")

    def test_completed_report_has_fifty_rows_and_exact_literature_matching(self):
        from single_agent.tests.helpers import toy_state
        state = initial_state().with_hypotheses([
            replace(toy_state().hypotheses[0], id="REPORT_TEST", supporting_evidence=(), conflicting_evidence=())
        ])
        operations = [{"type":"CANONICAL_RESIDUE_SUBSTITUTION","position":4,
                       "from_residue":"D","to_residue":"A"}]
        candidate = _candidate_from_operations(state, operations, hypothesis_id="REPORT_TEST")
        from single_agent.state import StateStore
        from generation.combiner import operation_semantic_fingerprint
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            source = output / "agent"
            (output / "scheduler.json").write_text(json.dumps({"status":"COMPLETED"}))
            (output / "protocol.json").write_text(json.dumps({"source_agent_output":str(source)}))
            StateStore.save(output / "initial-state.json", state)
            for seed in range(42, 52):
                StateStore.save(source / f"seed{seed}/state.json", state.with_candidates([candidate]))
                for method in METHODS:
                    directory = output / method / f"seed{seed}"
                    directory.mkdir(parents=True)
                    (directory / "locked-pool.json").write_text(json.dumps({"proposals":[{
                        "proposal_index":1, "status":"VALID_UNIQUE", "candidate_id":candidate.id,
                        "operation_signature":operation_semantic_fingerprint(operations),
                        "normalized_operations":operations}]}))
                    (directory / "evaluations.json").write_text(json.dumps({"evaluations":{
                        candidate.id:{"qualified":True}}}))
                    if method == "no_evaluator":
                        StateStore.save(directory / "state.json", state.with_candidates([candidate]))
                        (directory / "result.json").write_text('{}')
            result = report(output)
            self.assertEqual(len(result["runs"]), 50)
            self.assertTrue(all(row["literature_hits"] == ["D4A"] for row in result["runs"]))
            self.assertIn("**", (output / "RESULTS.md").read_text())

    def test_scheduler_runs_complete_method_barriers_in_requested_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            events = []
            def phase(_output, method, parallel, recorded):
                self.assertEqual(parallel, 10)
                events.append(method)
                recorded.append({"event":"METHOD_COMPLETED","method":method})
            (output / "controls-preflight.json").write_text(json.dumps({"status":"PASSED"}))
            with patch("experiments.aurein_generation.comparisons._verify", return_value={}), \
                 patch("experiments.aurein_generation.comparisons._run_phase", side_effect=phase), \
                 patch("experiments.aurein_generation.comparisons.report"):
                run_all(output, 10)
            self.assertEqual(events, list(METHODS))
            self.assertEqual(json.loads((output / "scheduler.json").read_text())["status"], "COMPLETED")


if __name__ == "__main__":
    unittest.main()
