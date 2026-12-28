from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from generation.modification_events import modification_event_from_operation
from single_agent.state import (
    Candidate,
    CandidateStatus,
    ConstraintCheck,
    Edit,
    ParentChemicalContext,
    ObjectiveDirection,
)
from single_agent.tests.helpers import toy_state
from single_agent.tools.amp import FullModificationScreeningTool
from single_agent.tools.jiayifilter import (
    PAIR_QUALIFICATION_RULE,
    JiayiFilterScreeningBackend,
    _prepare_entities,
    _reduce_predictions,
    pair_effect_direction,
    requalify_stored_state,
)
from smiles.compiler import CandidateStructureCompiler


def _generated_candidate(state, operation: dict, *, identifier: str = "candidate") -> Candidate:
    return Candidate(
        id=identifier,
        sequence=state.task.source_sequence,
        parent=state.task.source_sequence,
        edits=(Edit(edit_type=operation["type"], parameters=operation),),
        hypothesis_id="H1",
        rationale="Exercise the Ours-v8 input adapter.",
        constraint_check=ConstraintCheck(passed=True),
        tool_predictions={},
        external_evaluation=None,
        objective_delta=None,
        edit_distance=1,
        status=CandidateStatus.GENERATED,
        operations=(operation,),
    )


class JiayiFilterInputTests(unittest.TestCase):
    def test_screening_tool_defaults_to_pure_ours_v8_backend(self) -> None:
        self.assertIsInstance(
            FullModificationScreeningTool().backend,
            JiayiFilterScreeningBackend,
        )

    def test_generated_terminal_modification_uses_compiled_structure_and_event(self) -> None:
        state = toy_state()
        candidate = _generated_candidate(state, {"type": "C_TERMINAL_AMIDATION"})

        entities, parent_indices, modified_indices = _prepare_entities(state, (candidate,))

        self.assertEqual(parent_indices, [0])
        self.assertEqual(modified_indices, [1])
        self.assertNotEqual(entities[0].smiles, entities[1].smiles)
        self.assertEqual(entities[0].event["event_total_count"], 0)
        self.assertEqual(entities[1].event["c_terminal_amidation_event_count"], 1)
        self.assertEqual(entities[1].event["event_c_terminal_count"], 1)

    def test_modified_parent_events_are_inherited_by_generated_candidate(self) -> None:
        base = toy_state()
        compiler = CandidateStructureCompiler()
        inherited = {"type": "C_TERMINAL_AMIDATION"}
        inherited_structure = compiler.compile_operation(base.task.source_sequence, inherited)
        state = replace(
            base,
            task=replace(
                base.task,
                parent_chemical_context=ParentChemicalContext(
                    isomeric_smiles=inherited_structure.isomeric_smiles,
                    modification_events=(modification_event_from_operation(inherited),),
                    reconstruction_operations=(inherited,),
                ),
            ),
        )
        candidate = _generated_candidate(
            state,
            {"type": "N_TERMINAL_ACETYLATION"},
        )

        entities, _, _ = _prepare_entities(state, (candidate,))

        self.assertEqual(entities[0].event["event_total_count"], 1)
        self.assertEqual(entities[1].event["event_total_count"], 2)
        self.assertEqual(entities[1].event["c_terminal_amidation_event_count"], 1)
        self.assertEqual(entities[1].event["n_terminal_acetylation_event_count"], 1)

    def test_event_backed_candidate_keeps_exact_structure_and_event(self) -> None:
        state = toy_state()
        operation = {"type": "N_TERMINAL_ACETYLATION"}
        compiled = CandidateStructureCompiler().compile_operation(
            state.task.source_sequence,
            operation,
        )
        candidate = Candidate(
            id="event-backed",
            sequence=state.task.source_sequence,
            parent=state.task.source_sequence,
            edits=(Edit(edit_type=operation["type"]),),
            hypothesis_id="H1",
            rationale="Exercise the exact-structure adapter.",
            constraint_check=ConstraintCheck(passed=True),
            tool_predictions={},
            external_evaluation=None,
            objective_delta=None,
            edit_distance=1,
            status=CandidateStatus.GENERATED,
            event_backed_input={
                "isomeric_smiles": compiled.isomeric_smiles,
                "modification_events": [modification_event_from_operation(operation)],
            },
        )

        entities, _, _ = _prepare_entities(state, (candidate,))

        self.assertEqual(entities[1].smiles, compiled.isomeric_smiles)
        self.assertEqual(entities[1].event["n_terminal_acetylation_event_count"], 1)

    def test_pair_argmax_qualifies_low_delta_without_target_threshold(self) -> None:
        base = toy_state()
        state = replace(
            base,
            task=replace(
                base.task,
                objective=replace(base.task.objective, target_delta=0.15),
            ),
        )
        candidate = _generated_candidate(
            state,
            {"type": "N_TERMINAL_ACETYLATION"},
        )
        fold = {
            "parent_active": np.array([0.50]),
            "modified_active": np.array([0.51]),
            "pair_probabilities": np.array([[0.60, 0.25, 0.15]]),
            "toxicity": {},
        }

        evaluation = _reduce_predictions(state, (candidate,), [fold] * 5)[0]

        self.assertLess(evaluation["objective_delta"], state.task.objective.target_delta)
        self.assertTrue(evaluation["qualified"])
        self.assertEqual(evaluation["effect_direction"], "improve")
        self.assertEqual(evaluation["qualification_rule"], PAIR_QUALIFICATION_RULE)
        self.assertEqual(
            set(evaluation["secondary_scores"]),
            {
                "parent_active_probability",
                "pair_improve_probability",
                "pair_neutral_probability",
                "pair_worsen_probability",
            },
        )

    def test_pair_argmax_uses_all_three_probabilities(self) -> None:
        self.assertEqual(
            pair_effect_direction(
                {
                    "pair_improve_probability": 0.31,
                    "pair_neutral_probability": 0.32,
                    "pair_worsen_probability": 0.37,
                }
            ),
            "worsen",
        )

    def test_neutral_objective_uses_pair_probability_for_rank_and_gate(self) -> None:
        from single_agent.tools.jiayifilter import _reduce_predictions

        base = toy_state()
        state = replace(base, task=replace(
            base.task, objective=replace(base.task.objective, direction=ObjectiveDirection.NEUTRAL),
        ))
        candidate = _generated_candidate(state, {"type": "N_TERMINAL_ACETYLATION"})
        fold = {
            "parent_active": np.array([0.50]),
            "modified_active": np.array([0.80]),
            "pair_probabilities": np.array([[0.22, 0.55, 0.23]]),
            "toxicity": {},
        }
        result = _reduce_predictions(state, (candidate,), [fold] * 5)[0]
        self.assertEqual(result["effect_direction"], "neutral")
        self.assertTrue(result["qualified"])
        self.assertAlmostEqual(result["objective_delta"], 0.55)
        self.assertAlmostEqual(result["target_score"], 0.80)
        fold["pair_probabilities"] = np.array([[0.40, 0.35, 0.25]])
        rejected = _reduce_predictions(state, (candidate,), [fold] * 5)[0]
        self.assertEqual(rejected["effect_direction"], "improve")
        self.assertFalse(rejected["qualified"])
        self.assertAlmostEqual(rejected["objective_delta"], 0.35)

    def test_stored_state_can_be_requalified_without_model_inference(self) -> None:
        from single_agent.tests.helpers import evaluated_candidate

        candidate = evaluated_candidate(1, objective_delta=0.01, qualified=False)
        candidate = replace(
            candidate,
            external_evaluation=replace(
                candidate.external_evaluation,
                secondary_scores={
                    "pair_improve_probability": 0.61,
                    "pair_neutral_probability": 0.09,
                    "pair_worsen_probability": 0.30,
                },
            ),
        )
        base = toy_state()
        state = replace(
            base.with_candidates([candidate], diversity=0.5, uncertainty=0.2),
            task=replace(
                base.task,
                objective=replace(base.task.objective, target_delta=0.05),
            ),
        )

        updated, summary = requalify_stored_state(state)

        result = updated.candidates.candidates[0]
        self.assertTrue(result.external_evaluation.qualified)
        self.assertEqual(result.status, CandidateStatus.SELECTED)
        self.assertEqual(result.tool_predictions["screening"]["effect_direction"], "improve")
        self.assertEqual(summary["changed_qualification_count"], 1)
        self.assertTrue(summary["legacy_target_delta_removed"])
        self.assertIsNone(updated.task.objective.target_delta)
        self.assertEqual(
            updated.memory.decision_history[-1]["action"],
            "REQUALIFY_STORED_EVALUATIONS",
        )


if __name__ == "__main__":
    unittest.main()
