"""Regression checks for the new Q3 50-slot accounting."""
import json

from experiments.q3_ikq.open_50 import BUDGET, PLANNER, RAW_BATCHES, SLOTS, _initial_state, _request_raw
from experiments.q3_ikq.report_open_50 import _recommendations


def test_raw_budget_and_q3_schema():
    class Client:
        def complete_json(self, *, user_prompt, schema, **kwargs):
            prompt = json.loads(user_prompt)
            array = schema["properties"]["candidates"]
            count = prompt["candidate_count"]
            assert array["minItems"] == array["maxItems"] == count
            assert prompt["batch_count"] == len(RAW_BATCHES)
            operation = array["items"]["properties"]["operations"]["items"]
            assert "FOUR_METHOXY_DECANOYL_C10" in json.dumps(operation)
            return type("Result", (), {"payload": {"candidates": [{}] * count}})()

    state = _initial_state()
    assert state.task.generation_requirement.desired_candidates == PLANNER.slot_budget == BUDGET.slot_budget == SLOTS
    assert sum(len(_request_raw(Client(), state, index)) for index in range(len(RAW_BATCHES))) == SLOTS


def test_posthoc_predictions_do_not_filter_control_recommendations():
    proposals = [{"candidate_id": "improve"}, {"candidate_id": "worsen"}]
    scores = {"improve": {"qualified": True}, "worsen": {"qualified": False}}
    assert _recommendations("feedback", proposals, scores) == proposals[:1]
    for method in ("no_evaluator", "raw_llm", "retrieval_only", "random"):
        assert _recommendations(method, proposals, scores) == proposals
