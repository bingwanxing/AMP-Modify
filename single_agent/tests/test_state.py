from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from single_agent.state import (
    Candidate,
    CandidateStatus,
    ConstraintCheck,
    DesignState,
    Edit,
    ObjectiveDirection,
    ObjectiveSpec,
    ParentChemicalContext,
    StateStore,
    StateValidationError,
)
from smiles.compiler import CandidateStructureCompiler
from single_agent.tests.helpers import ROOT, evaluated_candidate, toy_state


class StateTests(unittest.TestCase):
    def test_toy_state_round_trip_is_stable(self) -> None:
        state = toy_state()
        restored = DesignState.from_dict(state.to_dict())
        self.assertEqual(restored, state)
        self.assertEqual(restored.fingerprint(), state.fingerprint())

    def test_directional_delta_is_positive_toward_user_goal(self) -> None:
        improve = ObjectiveSpec("activity", ObjectiveDirection.IMPROVE)
        worsen = ObjectiveSpec("activity", ObjectiveDirection.WORSEN)
        self.assertAlmostEqual(improve.directional_delta(0.4, 0.6), 0.2)
        self.assertAlmostEqual(worsen.directional_delta(0.6, 0.4), 0.2)

    def test_task_requires_a_supported_jiayifilter_target_family(self) -> None:
        value = toy_state().to_dict()
        value["task"]["target_family"] = "unsupported family"
        with self.assertRaisesRegex(StateValidationError, "target_family"):
            DesignState.from_dict(value)

    def test_with_candidates_reconciles_derived_statistics(self) -> None:
        candidates = [
            evaluated_candidate(1, objective_delta=0.2, qualified=True),
            evaluated_candidate(2, objective_delta=0.1, qualified=False),
        ]
        state = toy_state().with_candidates(candidates, diversity=0.4, uncertainty=0.2)
        statistics = state.search.candidate_statistics
        self.assertEqual(statistics.num_generated, 2)
        self.assertEqual(statistics.num_valid, 2)
        self.assertEqual(statistics.num_qualified, 1)
        self.assertAlmostEqual(statistics.best_objective_delta, 0.2)
        self.assertAlmostEqual(statistics.mean_top_k_score, 0.15)

    def test_stale_candidate_statistics_are_rejected(self) -> None:
        value = toy_state().to_dict()
        value["search"]["candidate_statistics"]["num_generated"] = 1
        with self.assertRaisesRegex(StateValidationError, "inconsistent"):
            DesignState.from_dict(value)

    def test_cross_state_edit_budget_is_enforced(self) -> None:
        state = toy_state()
        candidate = replace(
            evaluated_candidate(1, objective_delta=0.2, qualified=True),
            edit_distance=4,
        )
        with self.assertRaisesRegex(StateValidationError, "max_edits"):
            state.with_candidates([candidate])

    def test_iteration_update_tracks_stagnation_and_budget(self) -> None:
        updated = toy_state().advance_iteration(0.0)
        self.assertEqual(updated.search.iteration, 2)
        self.assertEqual(updated.search.budget.remaining_iterations, 8)
        self.assertEqual(updated.search.progress.stagnation_rounds, 1)

    def test_state_store_uses_complete_round_trip(self) -> None:
        state = toy_state()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            StateStore.save(path, state)
            self.assertEqual(StateStore.load(path), state)
            self.assertFalse(list(path.parent.glob(".*.tmp")))

    def test_all_json_schemas_are_parseable(self) -> None:
        schema_dir = ROOT / "single_agent" / "schemas"
        schemas = list(schema_dir.glob("*.schema.json"))
        self.assertGreaterEqual(len(schemas), 6)
        for path in schemas:
            with self.subTest(path=path.name):
                value = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(value["$schema"], "https://json-schema.org/draft/2020-12/schema")

    def test_state_instance_matches_json_schema(self) -> None:
        state = toy_state()
        self.assertEqual(DesignState.from_dict(state.to_dict()), state)

    def test_task_round_trip_preserves_reconstructible_parent_chemistry(self) -> None:
        base = toy_state()
        operation = {"type": "C_TERMINAL_AMIDATION"}
        parent = CandidateStructureCompiler().compile_operation(
            base.task.source_sequence, operation
        )
        context = ParentChemicalContext(
            isomeric_smiles=parent.isomeric_smiles,
            modification_events=(
                {
                    "normalized_name": "C_TERMINAL_AMIDATION",
                    "macro_category": "TERMINAL_MODIFICATION",
                    "subtype_status": "SELECTED",
                    "position_scope": "C_TERMINUS",
                },
            ),
            reconstruction_operations=(operation,),
        )
        state = replace(base, task=replace(base.task, parent_chemical_context=context))
        restored = DesignState.from_dict(state.to_dict())
        self.assertEqual(restored.task.parent_chemical_context, context)
        self.assertTrue(restored.task.parent_chemical_context.automatically_extendable)

    def test_parent_reconstruction_must_match_declared_smiles(self) -> None:
        value = toy_state().to_dict()
        value["task"]["parent_chemical_context"] = {
            "isomeric_smiles": CandidateStructureCompiler().compile_parent(
                value["task"]["source_sequence"]
            ).isomeric_smiles,
            "modification_events": [
                {
                    "normalized_name": "C_TERMINAL_AMIDATION",
                    "macro_category": "TERMINAL_MODIFICATION",
                    "subtype_status": "SELECTED",
                }
            ],
            "reconstruction_operations": [{"type": "C_TERMINAL_AMIDATION"}],
        }
        with self.assertRaisesRegex(StateValidationError, "do not reproduce"):
            DesignState.from_dict(value)

    def test_event_backed_selected_type_is_valid_without_a_generated_operation(self) -> None:
        base = toy_state()
        constrained_task = replace(
            base.task,
            hard_constraints=replace(
                base.task.hard_constraints,
                allowed_edit_types=("PEGYLATION",),
            ),
        )
        state = replace(base, task=constrained_task)
        candidate = Candidate(
            id="PEG-C1",
            sequence=state.task.source_sequence,
            parent=state.task.source_sequence,
            edits=(Edit(edit_type="PEGYLATION", position=3),),
            hypothesis_id="H1",
            rationale="Externally supplied PEGylated structure.",
            constraint_check=ConstraintCheck(passed=True),
            tool_predictions={},
            external_evaluation=None,
            objective_delta=None,
            edit_distance=1,
            status=CandidateStatus.GENERATED,
            operations=(),
            event_backed_input={
                "display_sequence": "KWLKKLAGVAKAL-[PEG]",
                "isomeric_smiles": "CC",
                "modification_events": [
                    {
                        "normalized_name": "PEGYLATION",
                        "macro_category": "PENDANT_GROUP",
                        "subtype_status": "CUSTOM",
                        "custom_spec": {"kind": "EXTERNAL_STRUCTURE"},
                    }
                ],
            },
        )
        updated = state.with_candidates([candidate])
        self.assertEqual(updated.candidates.candidates[0].event_backed_input["isomeric_smiles"], "CC")


if __name__ == "__main__":
    unittest.main()
