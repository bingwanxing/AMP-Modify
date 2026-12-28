"""Validated read-only access to a versioned knowledge artifact."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterator


class KnowledgeStoreError(RuntimeError):
    pass


class KnowledgeStore:
    def __init__(self, database_path: Path, manifest_path: Path | None = None) -> None:
        self.database_path = database_path.resolve()
        self.manifest_path = (manifest_path or database_path.with_name("knowledge_manifest.json")).resolve()
        if not self.database_path.is_file():
            raise KnowledgeStoreError(f"knowledge database not found: {self.database_path}")
        if not self.manifest_path.is_file():
            raise KnowledgeStoreError(f"knowledge manifest not found: {self.manifest_path}")
        try:
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise KnowledgeStoreError(f"invalid knowledge manifest: {exc}") from exc
        self.knowledge_version = str(self.manifest.get("knowledge_version", ""))
        if not self.knowledge_version:
            raise KnowledgeStoreError("manifest has no knowledge_version")
        self._validate_metadata()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            f"file:{self.database_path.as_posix()}?mode=ro&immutable=1",
            uri=True,
            timeout=30,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        return connection

    def _validate_metadata(self) -> None:
        manifest_hash = hashlib.sha256(
            json.dumps(self.manifest, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("ascii")
        ).hexdigest()
        try:
            with self.connect() as connection:
                metadata = dict(connection.execute("SELECT key, value FROM knowledge_metadata"))
        except sqlite3.Error as exc:
            raise KnowledgeStoreError(f"knowledge database is invalid: {exc}") from exc
        if metadata.get("knowledge_version") != self.knowledge_version:
            raise KnowledgeStoreError("manifest and SQLite knowledge versions differ")
        if metadata.get("manifest_hash") != manifest_hash:
            raise KnowledgeStoreError("manifest and SQLite manifest hashes differ")

    def cards(self, modification_type: str) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT card_json
                FROM evidence_cards
                WHERE modification_type = ? AND runtime_eligible = 1
                ORDER BY evidence_id
                """,
                (modification_type,),
            ).fetchall()
        return [json.loads(row["card_json"]) for row in rows]

    def prior_rows(self, modification_type: str) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute(
                """
                SELECT target_family, dominant_effect_label, median_delta_log2_mic,
                       observation_count, direction_consistency
                FROM pair_effects
                WHERE modification_type = ? AND runtime_eligible = 1
                ORDER BY effect_id
                """,
                (modification_type,),
            ).fetchall()

    def iter_heldout_records(self, roles: tuple[str, ...]) -> Iterator[dict[str, Any]]:
        placeholders = ",".join("?" for _ in roles)
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM evidence_records
                WHERE evaluation_role IN ({placeholders}) AND endpoint = 'MIC'
                  AND chemical_pair_id IS NOT NULL
                ORDER BY evidence_record_id
                """,
                roles,
            ).fetchall()
        for row in rows:
            value = dict(row)
            if value.get("operation_json"):
                value["operation"] = json.loads(value["operation_json"])
            yield value
