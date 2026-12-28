"""Checkpointed batch generation from a CSV sequence source."""

from __future__ import annotations

import csv
import json
import os
import random
import re
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from generation.config import GenerationConfig
from generation.pipeline import CandidateGenerator
from generation.validator import GenerationRuleValidator


BATCH_SCHEMA_VERSION = "1.0"


class GeneratorProtocol(Protocol):
    def generate(self, raw_request: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class SourceSequence:
    source_row: int
    source_id: str | None
    parent_sequence: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_row": self.source_row,
            "source_id": self.source_id,
            "parent_sequence": self.parent_sequence,
        }


@dataclass(frozen=True)
class BatchPaths:
    root: Path

    @property
    def state(self) -> Path:
        return self.root / "state.json"

    @property
    def records(self) -> Path:
        return self.root / "records"

    @property
    def snapshot(self) -> Path:
        return self.root / "candidates.partial.json"

    @property
    def final(self) -> Path:
        return self.root / "candidates.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, value: dict[str, Any], *, compact: bool = False) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            if compact:
                json.dump(value, handle, ensure_ascii=True, separators=(",", ":"))
            else:
                json.dump(value, handle, ensure_ascii=True, indent=2, sort_keys=True)
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _load_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while limit:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def load_source_sequences(
    csv_path: Path,
    *,
    sequence_column: str,
    id_column: str | None,
    sequence_pattern: str,
    seed: int,
) -> tuple[list[SourceSequence], dict[str, int]]:
    """Read valid unique sequences and return them in a seeded random order."""

    _raise_csv_field_limit()
    records: list[SourceSequence] = []
    seen_sequences: set[str] = set()
    stats = {
        "source_row_count": 0,
        "valid_unique_sequence_count": 0,
        "invalid_sequence_count": 0,
        "duplicate_sequence_count": 0,
    }
    pattern = re.compile(sequence_pattern)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if sequence_column not in fieldnames:
            raise ValueError(
                f"CSV sequence column {sequence_column!r} not found; columns: {fieldnames}"
            )
        if id_column and id_column not in fieldnames:
            raise ValueError(f"CSV id column {id_column!r} not found; columns: {fieldnames}")
        for source_row, row in enumerate(reader, start=2):
            stats["source_row_count"] += 1
            sequence = (row.get(sequence_column) or "").strip()
            if pattern.fullmatch(sequence) is None:
                stats["invalid_sequence_count"] += 1
                continue
            if sequence in seen_sequences:
                stats["duplicate_sequence_count"] += 1
                continue
            seen_sequences.add(sequence)
            raw_id = (row.get(id_column) or "").strip() if id_column else ""
            records.append(
                SourceSequence(
                    source_row=source_row,
                    source_id=raw_id or None,
                    parent_sequence=sequence,
                )
            )

    stats["valid_unique_sequence_count"] = len(records)
    random.Random(seed).shuffle(records)
    return records, stats


class BatchCandidateGenerator:
    """Generate an exact global candidate target with per-sequence checkpoints."""

    def __init__(
        self,
        config: GenerationConfig,
        *,
        validator: GenerationRuleValidator | None = None,
        generator: GeneratorProtocol | None = None,
    ) -> None:
        self.config = config
        self.validator = validator or GenerationRuleValidator()
        self.generator = generator or CandidateGenerator(
            config,
            validator=self.validator,
        )

    def run(
        self,
        csv_path: Path,
        output_dir: Path,
        *,
        design_objective: dict[str, Any],
        target_candidate_count: int = 10_000,
        per_sequence_budget: int = 20,
        seed: int = 20_260_731,
        sequence_column: str = "Sequence",
        id_column: str | None = "ID",
        max_consecutive_failures: int = 3,
        snapshot_interval: int = 10,
    ) -> dict[str, Any]:
        self._validate_options(
            target_candidate_count,
            per_sequence_budget,
            max_consecutive_failures,
            snapshot_interval,
        )
        csv_path = csv_path.resolve()
        output_dir = output_dir.resolve()
        source_stat = csv_path.stat()
        source_signature = {
            "path": str(csv_path),
            "size_bytes": source_stat.st_size,
            "mtime_ns": source_stat.st_mtime_ns,
        }
        sequences, source_stats = load_source_sequences(
            csv_path,
            sequence_column=sequence_column,
            id_column=id_column,
            sequence_pattern=self.validator.registry["sequence"]["pattern"],
            seed=seed,
        )
        if not sequences:
            raise ValueError("CSV contains no valid unique sequences")

        objective_probe = self.validator.analyze_request(
            {
                "parent_sequence": sequences[0].parent_sequence,
                "allowed_modifications": list(self.validator.modification_types),
                "candidate_budget": max(
                    per_sequence_budget, len(self.validator.modification_types)
                ),
                "design_objective": design_objective,
            }
        )
        design_objective = objective_probe["normalized_request"]["design_objective"]

        paths = BatchPaths(output_dir)
        paths.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        paths.records.mkdir(mode=0o700, exist_ok=True)
        configuration = {
            "source": source_signature,
            "sequence_column": sequence_column,
            "id_column": id_column,
            "target_candidate_count": target_candidate_count,
            "per_sequence_budget": per_sequence_budget,
            "seed": seed,
            "max_consecutive_failures": max_consecutive_failures,
            "snapshot_interval": snapshot_interval,
            "allowed_modifications": list(self.validator.modification_types),
            "design_objective": design_objective,
            "rule_version": self.validator.registry["rule_version"],
            "model": {
                "model_id": self.config.model,
                "api_mode": self.config.api_mode,
                "stage1_mode": self.config.stage1_mode,
                "transport": self.config.transport,
            },
        }
        state = self._load_or_initialize_state(paths, configuration, source_stats)
        candidates, next_input_index, model_call_count, consecutive_failures = (
            self._restore_records(paths, sequences)
        )
        seen_candidate_ids = {item["candidate_id"] for item in candidates}
        started_at = state["started_at"]

        if len(candidates) >= target_candidate_count:
            return self._finish(
                paths,
                state,
                configuration,
                source_stats,
                candidates[:target_candidate_count],
                next_input_index,
                model_call_count,
                "COMPLETE",
            )

        for input_index in range(next_input_index, len(sequences)):
            source = sequences[input_index]
            request = {
                "parent_sequence": source.parent_sequence,
                "allowed_modifications": list(self.validator.modification_types),
                "candidate_budget": per_sequence_budget,
                "design_objective": design_objective,
            }
            result = self.generator.generate(request)
            selected_ids: list[str] = []
            for candidate in result.get("candidates", []):
                candidate_id = candidate["candidate_id"]
                if candidate_id in seen_candidate_ids:
                    continue
                if len(candidates) >= target_candidate_count:
                    break
                enriched = self._enrich_candidate(candidate, source, result)
                candidates.append(enriched)
                seen_candidate_ids.add(candidate_id)
                selected_ids.append(candidate_id)

            if selected_ids:
                consecutive_failures = 0
            else:
                consecutive_failures += 1
            model_call_count += result.get("summary", {}).get("model_call_count", 0)
            record = {
                "schema_version": BATCH_SCHEMA_VERSION,
                "batch_id": state["batch_id"],
                "input_index": input_index,
                "source": source.as_dict(),
                "selected_candidate_ids": selected_ids,
                "generation_result": result,
                "recorded_at": _utc_now(),
            }
            _write_json_atomic(
                paths.records / f"{input_index:06d}.json",
                record,
                compact=True,
            )

            processed_count = input_index + 1
            state = self._state_value(
                state=state,
                configuration=configuration,
                source_stats=source_stats,
                status="RUNNING",
                generated_count=len(candidates),
                processed_sequence_count=processed_count,
                next_input_index=processed_count,
                model_call_count=model_call_count,
                consecutive_failures=consecutive_failures,
                started_at=started_at,
            )
            _write_json_atomic(paths.state, state)
            if processed_count % snapshot_interval == 0:
                self._write_candidate_output(
                    paths.snapshot,
                    state,
                    configuration,
                    source_stats,
                    candidates,
                )
            print(
                json.dumps(
                    {
                        "event": "batch_progress",
                        "processed_sequence_count": processed_count,
                        "generated_count": len(candidates),
                        "target_candidate_count": target_candidate_count,
                        "last_sequence_status": result.get("status"),
                        "consecutive_zero_candidate_sequences": consecutive_failures,
                    },
                    ensure_ascii=True,
                    separators=(",", ":"),
                ),
                flush=True,
            )

            if len(candidates) >= target_candidate_count:
                return self._finish(
                    paths,
                    state,
                    configuration,
                    source_stats,
                    candidates,
                    processed_count,
                    model_call_count,
                    "COMPLETE",
                )
            if consecutive_failures >= max_consecutive_failures:
                return self._finish(
                    paths,
                    state,
                    configuration,
                    source_stats,
                    candidates,
                    processed_count,
                    model_call_count,
                    "STOPPED_TOO_MANY_FAILURES",
                )

        return self._finish(
            paths,
            state,
            configuration,
            source_stats,
            candidates,
            len(sequences),
            model_call_count,
            "SOURCE_EXHAUSTED",
        )

    def _load_or_initialize_state(
        self,
        paths: BatchPaths,
        configuration: dict[str, Any],
        source_stats: dict[str, int],
    ) -> dict[str, Any]:
        if paths.state.exists():
            state = _load_json_object(paths.state)
            if state.get("configuration") != configuration:
                raise ValueError(
                    "batch configuration differs from the existing checkpoint; "
                    "use a new output directory"
                )
            return state

        if any(paths.records.glob("*.json")):
            raise ValueError("batch records exist without state.json")
        now = _utc_now()
        state = {
            "schema_version": BATCH_SCHEMA_VERSION,
            "batch_id": str(uuid.uuid4()),
            "status": "RUNNING",
            "configuration": configuration,
            "source_stats": source_stats,
            "generated_count": 0,
            "processed_sequence_count": 0,
            "next_input_index": 0,
            "model_call_count": 0,
            "consecutive_zero_candidate_sequences": 0,
            "started_at": now,
            "updated_at": now,
        }
        _write_json_atomic(paths.state, state)
        return state

    def _restore_records(
        self,
        paths: BatchPaths,
        sequences: list[SourceSequence],
    ) -> tuple[list[dict[str, Any]], int, int, int]:
        candidates: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        model_calls = 0
        consecutive_failures = 0
        record_paths = sorted(paths.records.glob("*.json"))
        for expected_index, record_path in enumerate(record_paths):
            record = _load_json_object(record_path)
            if record.get("input_index") != expected_index:
                raise ValueError(f"non-contiguous batch record: {record_path}")
            if expected_index >= len(sequences):
                raise ValueError("batch record index exceeds current source sequence count")
            source = sequences[expected_index]
            if record.get("source") != source.as_dict():
                raise ValueError(f"source ordering mismatch at batch index {expected_index}")
            result = record["generation_result"]
            selected_ids = set(record.get("selected_candidate_ids", []))
            selected_count = 0
            for candidate in result.get("candidates", []):
                candidate_id = candidate["candidate_id"]
                if candidate_id not in selected_ids or candidate_id in seen_ids:
                    continue
                candidates.append(self._enrich_candidate(candidate, source, result))
                seen_ids.add(candidate_id)
                selected_count += 1
            consecutive_failures = 0 if selected_count else consecutive_failures + 1
            model_calls += result.get("summary", {}).get("model_call_count", 0)
        return candidates, len(record_paths), model_calls, consecutive_failures

    @staticmethod
    def _enrich_candidate(
        candidate: dict[str, Any],
        source: SourceSequence,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "candidate_id": candidate["candidate_id"],
            "parent_sequence": source.parent_sequence,
            "source": {
                "source_row": source.source_row,
                "source_id": source.source_id,
            },
            "generation_request_id": result.get("request_id"),
            "operation": candidate["operation"],
            "display_sequence": candidate["display_sequence"],
            **({"selection_trace": candidate["selection_trace"]} if "selection_trace" in candidate else {}),
        }

    def _finish(
        self,
        paths: BatchPaths,
        state: dict[str, Any],
        configuration: dict[str, Any],
        source_stats: dict[str, int],
        candidates: list[dict[str, Any]],
        processed_count: int,
        model_call_count: int,
        status: str,
    ) -> dict[str, Any]:
        final_state = self._state_value(
            state=state,
            configuration=configuration,
            source_stats=source_stats,
            status=status,
            generated_count=len(candidates),
            processed_sequence_count=processed_count,
            next_input_index=processed_count,
            model_call_count=model_call_count,
            consecutive_failures=state.get(
                "consecutive_zero_candidate_sequences", 0
            ),
            started_at=state["started_at"],
        )
        final_state["completed_at"] = _utc_now()
        self._write_candidate_output(
            paths.final,
            final_state,
            configuration,
            source_stats,
            candidates,
        )
        _write_json_atomic(paths.state, final_state)
        return final_state

    @staticmethod
    def _state_value(
        *,
        state: dict[str, Any],
        configuration: dict[str, Any],
        source_stats: dict[str, int],
        status: str,
        generated_count: int,
        processed_sequence_count: int,
        next_input_index: int,
        model_call_count: int,
        consecutive_failures: int,
        started_at: str,
    ) -> dict[str, Any]:
        return {
            "schema_version": BATCH_SCHEMA_VERSION,
            "batch_id": state["batch_id"],
            "status": status,
            "configuration": configuration,
            "source_stats": source_stats,
            "generated_count": generated_count,
            "processed_sequence_count": processed_sequence_count,
            "next_input_index": next_input_index,
            "model_call_count": model_call_count,
            "consecutive_zero_candidate_sequences": consecutive_failures,
            "started_at": started_at,
            "updated_at": _utc_now(),
        }

    @staticmethod
    def _write_candidate_output(
        path: Path,
        state: dict[str, Any],
        configuration: dict[str, Any],
        source_stats: dict[str, int],
        candidates: list[dict[str, Any]],
    ) -> None:
        value = {
            "schema_version": BATCH_SCHEMA_VERSION,
            "batch_id": state["batch_id"],
            "status": state["status"],
            "source": {
                **configuration["source"],
                "sequence_column": configuration["sequence_column"],
                "id_column": configuration["id_column"],
                **source_stats,
            },
            "generation": {
                "target_candidate_count": configuration["target_candidate_count"],
                "per_sequence_budget": configuration["per_sequence_budget"],
                "seed": configuration["seed"],
                "allowed_modifications": configuration["allowed_modifications"],
                "design_objective": configuration["design_objective"],
                "rule_version": configuration["rule_version"],
                **configuration["model"],
            },
            "summary": {
                "generated_count": len(candidates),
                "processed_sequence_count": state["processed_sequence_count"],
                "model_call_count": state["model_call_count"],
                "started_at": state["started_at"],
                "updated_at": state["updated_at"],
            },
            "candidates": candidates,
        }
        _write_json_atomic(path, value)

    def _validate_options(
        self,
        target_candidate_count: int,
        per_sequence_budget: int,
        max_consecutive_failures: int,
        snapshot_interval: int,
    ) -> None:
        if target_candidate_count < 1:
            raise ValueError("target_candidate_count must be positive")
        max_budget = self.validator.registry["generation"]["max_candidate_budget"]
        if not 1 <= per_sequence_budget <= max_budget:
            raise ValueError(f"per_sequence_budget must be between 1 and {max_budget}")
        if max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be positive")
        if snapshot_interval < 1:
            raise ValueError("snapshot_interval must be positive")
