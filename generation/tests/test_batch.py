from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from generation.batch import BatchCandidateGenerator, load_source_sequences
from generation.config import GenerationConfig
from generation.validator import GenerationRuleValidator


DESIGN_OBJECTIVE = {
    "target_family": "STAPHYLOCOCCACEAE",
    "relative_to": "PARENT",
    "objectives": [
        {
            "property": "ANTIMICROBIAL_ACTIVITY",
            "desired_trend": "IMPROVE",
            "priority": 1,
        }
    ],
}


class FakeBatchGenerator:
    def __init__(self, *, candidates_per_sequence: int = 2) -> None:
        self.candidates_per_sequence = candidates_per_sequence
        self.calls = 0

    def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        sequence = request["parent_sequence"]
        candidates = []
        for index in range(self.candidates_per_sequence):
            digest = hashlib.sha256(f"{sequence}:{index}".encode("ascii")).hexdigest()
            candidates.append(
                {
                    "candidate_id": digest,
                    "operation": {"type": "C_TERMINAL_AMIDATION"},
                    "display_sequence": f"{sequence}-NH2-{index}",
                }
            )
        return {
            "status": "SUCCESS" if candidates else "GENERATION_FAILED",
            "request_id": f"request-{self.calls}",
            "summary": {"model_call_count": 1},
            "candidates": candidates,
            "generation_failures": [],
        }


class BatchGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = GenerationRuleValidator()
        self.config = GenerationConfig(api_key="fake")

    @staticmethod
    def _write_csv(path: Path, sequences: list[tuple[str, str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ID", "Sequence"])
            writer.writerows(sequences)

    def test_source_loader_filters_invalid_and_duplicate_sequences(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            csv_path = Path(temporary) / "source.csv"
            self._write_csv(
                csv_path,
                [("1", "AAAAA"), ("2", "AA"), ("3", "AAAAA"), ("4", "CCCCC")],
            )
            records, stats = load_source_sequences(
                csv_path,
                sequence_column="Sequence",
                id_column="ID",
                sequence_pattern=self.validator.registry["sequence"]["pattern"],
                seed=7,
            )
        self.assertEqual({item.parent_sequence for item in records}, {"AAAAA", "CCCCC"})
        self.assertEqual(stats["invalid_sequence_count"], 1)
        self.assertEqual(stats["duplicate_sequence_count"], 1)

    def test_batch_reaches_exact_target_and_completed_run_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            csv_path = root / "source.csv"
            output_dir = root / "output"
            self._write_csv(csv_path, [("1", "AAAAA"), ("2", "CCCCC")])
            fake = FakeBatchGenerator(candidates_per_sequence=2)
            runner = BatchCandidateGenerator(
                self.config,
                validator=self.validator,
                generator=fake,
            )
            state = runner.run(
                csv_path,
                output_dir,
                design_objective=DESIGN_OBJECTIVE,
                target_candidate_count=3,
                per_sequence_budget=20,
                snapshot_interval=1,
            )
            self.assertEqual(state["status"], "COMPLETE")
            self.assertEqual(state["generated_count"], 3)
            self.assertEqual(fake.calls, 2)
            with (output_dir / "candidates.json").open(encoding="utf-8") as handle:
                final = json.load(handle)
            self.assertEqual(len(final["candidates"]), 3)
            self.assertTrue(all("parent_sequence" in item for item in final["candidates"]))
            self.assertEqual(final["generation"]["design_objective"], DESIGN_OBJECTIVE)

            second_fake = FakeBatchGenerator(candidates_per_sequence=2)
            resumed = BatchCandidateGenerator(
                self.config,
                validator=self.validator,
                generator=second_fake,
            ).run(
                csv_path,
                output_dir,
                design_objective=DESIGN_OBJECTIVE,
                target_candidate_count=3,
                per_sequence_budget=20,
                snapshot_interval=1,
            )
            self.assertEqual(resumed["status"], "COMPLETE")
            self.assertEqual(second_fake.calls, 0)

    def test_batch_stops_after_consecutive_zero_candidate_results(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            csv_path = root / "source.csv"
            output_dir = root / "output"
            self._write_csv(
                csv_path,
                [("1", "AAAAA"), ("2", "CCCCC"), ("3", "DDDDD")],
            )
            fake = FakeBatchGenerator(candidates_per_sequence=0)
            state = BatchCandidateGenerator(
                self.config,
                validator=self.validator,
                generator=fake,
            ).run(
                csv_path,
                output_dir,
                design_objective=DESIGN_OBJECTIVE,
                target_candidate_count=3,
                max_consecutive_failures=2,
            )
            self.assertEqual(state["status"], "STOPPED_TOO_MANY_FAILURES")
            self.assertEqual(state["processed_sequence_count"], 2)
            self.assertEqual(fake.calls, 2)


if __name__ == "__main__":
    unittest.main()
