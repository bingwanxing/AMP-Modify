"""Run Aurein no-evaluator and three proposal controls in sequential 10-seed phases."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

from generation.endpoints import api_base_url
from knowledge.evidence import RulesOnlyEvidenceProvider
from knowledge.retrieval import SQLiteEvidenceProvider
from single_agent.ablation_benchmark import (
    NoEvaluatorPolicyController,
    NoEvaluatorReasoner,
    NoEvaluatorScreeningTool,
)
from single_agent.dynamic_budget import DynamicBudgetConfig
from single_agent.exp5_baselines import make_proposals, random_operations, retrieval_operations
from single_agent.exp6_benchmark import AuditedHybridPlanner
from single_agent.exp6_pilot import AuditedPlannerClient, write_json
from single_agent.executor import AgentExecutor
from single_agent.model_client import (
    PlannerModelConfig,
    create_planner_model_client,
)
from single_agent.modification_space import compile_generation_constraints, enumerate_operations
from single_agent.planner import EditStrategy, PlannerAction, PlannerConfig
from single_agent.proposal_benchmark import (
    MeteredModelClient,
    ProposalBenchmarkError,
    _agent_proposal_slot_count,
    _agent_proposals,
    _candidate_from_operations,
    _evaluation_decision,
    _raw_response_schema,
    _raw_unique_candidates,
    _request_raw_batch,
    _validate_raw_proposal,
)
from single_agent.reasoner import LLMReasonerConfig
from single_agent.state import Candidate, DesignState, StateStore
from single_agent.tools import AmpToolRegistry, ToolContext
from single_agent.tools.amp import (
    CandidateGenerationTool,
    ConstraintCheckingTool,
    FullModificationScreeningTool,
    MatchedPairKnowledgeTool,
    SequenceAnalysisTool,
)
from single_agent.tools.jiayifilter import pair_effect_direction
from smiles.compiler import CandidateStructureCompiler

from experiments.aurein_generation.backend import AureinBackend
from experiments.aurein_generation.run import (
    CANONICAL,
    CASE,
    DEFAULT_OUTPUT as SOURCE_OUTPUT,
    ROOT,
    SEEDS,
    digest,
    failure_type,
    now,
    read_json,
)

METHODS = ("no_evaluator", "raw_llm", "retrieval_only", "random")
DEFAULT_OUTPUT = ROOT / "outputs/aurein_generation_controls_seed42_51_20261212"
SOURCE_DB = ROOT / "artifacts/knowledge/v1.0.0/amp_matched_pairs.sqlite"
SOURCE_MANIFEST = ROOT / "artifacts/knowledge/v1.0.0/knowledge_manifest.json"
BASELINE_SIZE = 100
BATCH_SIZE = 20


def _text_matches(value: Any, markers: Sequence[str], numeric_ids: Sequence[str]) -> bool:
    text = str(value or "").casefold()
    if any(marker.casefold() in text for marker in markers if marker):
        return True
    return any(re.search(rf"(?<![0-9]){re.escape(item)}(?![0-9])", text) for item in numeric_ids)


def build_filtered_knowledge(output: Path) -> dict[str, Any]:
    """Remove Aurein parent, paper, variants and all linked records from retrieval."""
    destination = output / "knowledge" / "amp_matched_pairs.filtered.sqlite"
    manifest_path = output / "knowledge" / "knowledge_manifest.json"
    filter_path = output / "knowledge" / "filter_manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if filter_path.is_file():
        manifest = read_json(filter_path)
        if manifest["source_sha256"] != digest(SOURCE_DB):
            raise ValueError("Source knowledge database changed after Aurein filter was frozen")
        if digest(destination) != manifest["filtered_sha256"]:
            raise ValueError("Filtered knowledge database changed after freeze")
        return manifest

    block = read_json(CASE / "holdout_blocklist.json")
    parent = str(block["parent_sequence"])
    ids = [str(item) for item in block["peptide_ids_parent_keep_mic"] + block["peptide_ids_modified_dropped"]]
    markers = [parent, str(block["parent_name"]), str(block["doi_gold_paper"]),
               *map(str, block.get("publications", []))]
    for position in range(len(parent)):
        if parent[position] != "A":
            markers.append(parent[:position] + "A" + parent[position + 1:])
    numeric_ids = list(dict.fromkeys(ids))

    source = sqlite3.connect(f"file:{SOURCE_DB}?mode=ro", uri=True)
    target = sqlite3.connect(destination)
    try:
        source.backup(target)
        target.row_factory = sqlite3.Row
        counts: dict[str, int] = {}
        source_record_ids: set[str] = set()
        global_pair_ids: set[str] = set()
        blocked_pairs: set[str] = set()
        blocked_records: set[str] = set()

        for row in target.execute("SELECT source_record_id, raw_json FROM source_records"):
            if _text_matches(row["raw_json"], markers, numeric_ids):
                source_record_ids.add(str(row["source_record_id"]))
        for row in target.execute("SELECT chemical_pair_id, parent_sequence, modified_display, operation_json, source_reference_id, limitations_json, exclusion_reasons_json FROM chemical_pairs"):
            if any(_text_matches(row[key], markers, numeric_ids) for key in row.keys() if key != "chemical_pair_id"):
                blocked_pairs.add(str(row["chemical_pair_id"]))
        for row in target.execute("SELECT evidence_record_id, source_record_id, chemical_pair_id, parent_sequence, operation_json, source_reference_id, exclusion_reasons_json FROM evidence_records"):
            if (str(row["source_record_id"]) in source_record_ids or
                any(_text_matches(row[key], markers, numeric_ids) for key in row.keys()
                    if key not in {"evidence_record_id", "chemical_pair_id"})):
                blocked_records.add(str(row["evidence_record_id"]))
                if row["chemical_pair_id"]:
                    blocked_pairs.add(str(row["chemical_pair_id"]))
        for row in target.execute("SELECT evidence_id, chemical_pair_id, source_reference_id, card_json FROM evidence_cards"):
            if (row["chemical_pair_id"] in blocked_pairs or
                _text_matches(row["source_reference_id"], markers, numeric_ids) or
                _text_matches(row["card_json"], markers, numeric_ids)):
                if row["chemical_pair_id"]:
                    blocked_pairs.add(str(row["chemical_pair_id"]))
        for row in target.execute("SELECT global_pair_id, chemical_pair_id, raw_json, limitations_json, exclusion_reasons_json FROM supplement_pairs"):
            if any(_text_matches(row[key], markers, numeric_ids) for key in ("global_pair_id", "raw_json", "limitations_json", "exclusion_reasons_json")):
                global_pair_ids.add(str(row["global_pair_id"]))
                if row["chemical_pair_id"]:
                    blocked_pairs.add(str(row["chemical_pair_id"]))

        def delete(table: str, where: str, values: Sequence[Any]) -> None:
            cursor = target.execute(f'DELETE FROM "{table}" WHERE {where}', tuple(values))
            counts[table] = counts.get(table, 0) + max(cursor.rowcount, 0)

        def delete_by_ids(table: str, column: str, values: set[str]) -> None:
            if not values:
                return
            items = sorted(values)
            for offset in range(0, len(items), 500):
                batch = items[offset:offset + 500]
                delete(table, f'"{column}" IN (' + ",".join("?" for _ in batch) + ")", batch)

        delete_by_ids("evidence_cards", "chemical_pair_id", blocked_pairs)
        delete_by_ids("evidence_records", "chemical_pair_id", blocked_pairs)
        delete_by_ids("evidence_records", "evidence_record_id", blocked_records)
        delete_by_ids("pair_effects", "chemical_pair_id", blocked_pairs)
        delete_by_ids("chemical_pairs", "chemical_pair_id", blocked_pairs)
        delete_by_ids("source_records", "source_record_id", source_record_ids)
        delete_by_ids("supplement_pairs", "global_pair_id", global_pair_ids)
        delete_by_ids("supplement_pairs", "chemical_pair_id", blocked_pairs)
        delete_by_ids("supplement_metrics", "global_pair_id", global_pair_ids)
        delete_by_ids("supplement_metrics", "chemical_pair_id", blocked_pairs)
        delete_by_ids("leakage_exclusions", "evidence_record_id", blocked_records)

        checks = {
            "evidence_records": target.execute(
                "SELECT count(*) FROM evidence_records WHERE parent_sequence=? OR source_reference_id LIKE ?",
                (parent, f"%{block['doi_gold_paper']}%"),
            ).fetchone()[0],
            "evidence_cards": target.execute(
                "SELECT count(*) FROM evidence_cards WHERE source_reference_id LIKE ? OR card_json LIKE ?",
                (f"%{block['doi_gold_paper']}%", f"%{parent}%"),
            ).fetchone()[0],
            "chemical_pairs": target.execute(
                "SELECT count(*) FROM chemical_pairs WHERE parent_sequence=? OR source_reference_id LIKE ?",
                (parent, f"%{block['doi_gold_paper']}%"),
            ).fetchone()[0],
        }
        if any(checks.values()):
            raise ValueError(f"Aurein holdout rows remain in filtered KB: {checks}")
        target.commit()
    finally:
        target.close()
        source.close()
    shutil.copyfile(SOURCE_MANIFEST, manifest_path)
    manifest = {
        "source_sha256": digest(SOURCE_DB),
        "filtered_sha256": digest(destination),
        "manifest_sha256": digest(manifest_path),
        "excluded_markers": markers,
        "excluded_target_ids": numeric_ids,
        "blocked_source_record_count": len(source_record_ids),
        "blocked_evidence_record_count": len(blocked_records),
        "blocked_chemical_pair_count": len(blocked_pairs),
        "deleted_rows": counts,
        "post_filter_checks": checks,
        "runtime_eligible_heldout_records_in_source": 0,
    }
    write_json(filter_path, manifest)
    return manifest


class ControlKnowledgeProvider:
    def __init__(self, database: Path, manifest: Path):
        self.provider = SQLiteEvidenceProvider(database, manifest_path=manifest)
        self.empty = RulesOnlyEvidenceProvider(
            status="NO_MATCHED_EVIDENCE",
            limitation="Canonical substitution has no historical operation index; no transfer or target-specific evidence is available.",
        )

    def build_bundle(self, query: dict[str, Any]) -> dict[str, Any]:
        if query["modification_type"] == CANONICAL:
            return self.empty.build_bundle(query)
        return self.provider.build_bundle(query)


def initial_state(output: Path) -> DesignState:
    return StateStore.load(output / "initial-state.json")


def _freeze_protocol(output: Path, source: Path, filter_manifest: dict[str, Any]) -> dict[str, Any]:
    source_protocol = read_json(source / "protocol.json")
    config = PlannerModelConfig.from_env()
    if config.transport != "direct" or not config.api_key:
        raise ValueError("Direct API credentials are required for Aurein controls")
    if config.model != source_protocol["model"] or api_base_url(config.base_url) != source_protocol["api_base_url"]:
        raise ValueError("Control arms must use the same model and API endpoint as the completed Agent arm")
    parsimony_mode = bool(source_protocol.get("parsimony_mode", False))
    implementation_paths = [
        ROOT / "experiments/aurein_generation/backend.py",
        ROOT / "experiments/aurein_generation/run.py",
        ROOT / "experiments/aurein_generation/comparisons.py",
        ROOT / "single_agent/proposal_benchmark.py",
        ROOT / "single_agent/ablation_benchmark.py",
        ROOT / "single_agent/exp5_baselines.py",
        ROOT / "generation/combiner.py",
        ROOT / "generation/validator.py",
        ROOT / "smiles/compiler.py",
    ]
    if parsimony_mode:
        implementation_paths.extend([
            ROOT / "single_agent/dynamic_budget.py",
            ROOT / "single_agent/policy.py",
            ROOT / "single_agent/planner.py",
            ROOT / "single_agent/reasoner.py",
            ROOT / "single_agent/hybrid.py",
        ])
    assets = ROOT / "experiments/aurein_generation/assets/generation"
    no_eval_desc = (
        "LLM planner + filtered retrieval + generation/constraints; all evaluator output suppressed during search; same Aurein five-fold model applied after all proposals; only VERIFY disabled (REFINE/REANALYZE enabled under symmetric parsimony gate)."
        if parsimony_mode
        else "LLM planner + filtered retrieval + generation/constraints; all evaluator output suppressed during search; same Aurein five-fold model applied after all proposals; no VERIFY/REFINE."
    )
    frozen = {
        "experiment_id": "aurein_open_generation_controls_v1",
        "source_agent_output": str(source),
        "source_agent_protocol_sha256": digest(source / "protocol.json"),
        "source_agent_summary_sha256": digest(source / "RESULTS.md"),
        "source_agent_state_hashes": {str(seed): digest(source / f"seed{seed}/state.json") for seed in SEEDS},
        "seeds": list(SEEDS),
        "parallelism_per_method": 10,
        "method_order": list(METHODS),
        "phase_barrier": "all ten seeds including common post-hoc scoring finish before the next method starts",
        "model": config.model,
        "api_base_url": api_base_url(config.base_url),
        "temperature": 1.0,
        "top_p": 1.0,
        "max_output_tokens": source_protocol["max_output_tokens"],
        "budget": dict(source_protocol["budget"]),
        "objective": source_protocol["objective"],
        "registry": source_protocol["registry"],
        "evaluator": source_protocol["evaluation"],
        "asset_hashes": {str(p.relative_to(ROOT)): digest(p) for p in sorted(assets.rglob("*.json"))},
        "implementation_hashes": {str(p.relative_to(ROOT)): digest(p) for p in implementation_paths},
        "checkpoint_hashes": source_protocol["checkpoint_hashes"],
        "filtered_knowledge_database": str(output / "knowledge/amp_matched_pairs.filtered.sqlite"),
        "filtered_knowledge_sha256": filter_manifest["filtered_sha256"],
        "knowledge_manifest_sha256": filter_manifest["manifest_sha256"],
        "knowledge_filter_manifest_sha256": digest(output / "knowledge/filter_manifest.json"),
        "knowledge_filter_excluded_pair_count": filter_manifest["blocked_chemical_pair_count"],
        "knowledge_filter_excluded_evidence_record_count": filter_manifest["blocked_evidence_record_count"],
        "parent_only_task_sha256": digest(source / "initial-state.json"),
        "feature_manifest_sha256": digest(source / "features/manifest.json"),
        "methods": {
            "no_evaluator": no_eval_desc,
            "raw_llm": "Five independent 20-proposal LLM batches; no retrieval, planner state, candidate feedback or scoring during proposal generation.",
            "retrieval_only": "First ten eligible historical operations per supported type, round-robin; no LLM or evaluator-adaptive selection; no refill.",
            "random": "Uniform legal operation type and operation within type; one or two edits; seeded with run seed; invalid/duplicate slots are not refilled.",
        },
        "evaluation_timing": "All arms receive same Aurein holdout five-fold post-hoc scores; scores never enter proposal generation for controls.",
        "limitations": [
            "Prior operator has seen the Aurein gold; prompt contexts are isolated, but the study is not globally blind.",
            "Ten seeds repeat one parent peptide; they are not ten biological cases.",
            "Predicted improvement is a frozen model label, not measured MIC improvement.",
        ],
    }
    if parsimony_mode:
        frozen.update({
            "parsimony_mode": True,
            "agent_variant": "parsimony_v1_symmetric_no_evaluator",
            "single_edit_min_slots": 70,
            "unrestricted_no_evaluator": True,
        })
    return frozen


def prepare(output: Path, source: Path = SOURCE_OUTPUT) -> None:
    source_status = read_json(source / "summary.json")
    preflight = read_json(source / "preflight.json")
    if source_status["status_counts"] != {"COMPLETED": 10} or preflight.get("status") != "PASSED":
        raise ValueError("Completed, calibrated Aurein Agent arm required before controls")
    output.mkdir(parents=True, exist_ok=True)
    source_initial = source / "initial-state.json"
    initial_path = output / "initial-state.json"
    if initial_path.exists() and digest(initial_path) != digest(source_initial):
        raise ValueError("Initial task differs from the completed Agent arm")
    if not initial_path.exists():
        shutil.copyfile(source_initial, initial_path)
    features = output / "features"
    if not features.exists():
        features.symlink_to(source / "features", target_is_directory=True)
    elif not (features / "manifest.json").is_file():
        raise ValueError("Control output feature link is invalid")
    filter_manifest = build_filtered_knowledge(output)
    protocol = _freeze_protocol(output, source, filter_manifest)
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        if any(output.glob("*/seed*/run-report.json")):
            raise ValueError("Refusing to alter a started controls protocol")
    write_json(protocol_path, protocol)
    print(json.dumps({"prepared": str(output), "methods": list(METHODS),
                      "seeds": list(SEEDS), "filtered_pairs": filter_manifest["blocked_chemical_pair_count"],
                      "filtered_records": filter_manifest["blocked_evidence_record_count"]}), flush=True)


def preflight(output: Path) -> dict[str, Any]:
    """Exercise legal generation/retrieval without reading targets or calling the API."""
    from generation.validator import OPERATION_SCHEMA
    from generation.validator import load_json
    protocol = _verify(output)
    state = initial_state(output)
    legal = enumerate_operations(compile_generation_constraints(state, EditStrategy()))
    canonical = [item for item in legal if item["type"] == CANONICAL]
    if len(canonical) != 13 * 19:
        raise ValueError(f"Expected 247 canonical substitution operations; found {len(canonical)}")
    targets = []
    for position, residue in enumerate(state.task.source_sequence, start=1):
        if residue == "A":
            continue
        operation = {"type": CANONICAL, "position": position,
                     "from_residue": residue, "to_residue": "A"}
        candidate = _candidate_from_operations(state, [operation], hypothesis_id="STRUCTURE_PREFLIGHT")
        if candidate.sequence[position - 1] != "A" or candidate.sequence == candidate.parent:
            raise ValueError("Canonical proposal did not change its sequence")
        targets.append(candidate)
    if len(targets) != 12:
        raise ValueError(f"Expected 12 non-Ala positions including unmeasured K7A; found {len(targets)}")

    operation_schema = load_json(OPERATION_SCHEMA)
    if len(operation_schema.get("oneOf", [])) != 21:
        raise ValueError("Raw-LLM operation schema does not contain all 21 executable types")
    provider = _knowledge_provider(output)
    retrieved, retrieval_meta = retrieval_operations(state, provider=provider)
    serialized = json.dumps(retrieved, ensure_ascii=False, sort_keys=True)
    block = read_json(CASE / "holdout_blocklist.json")
    forbidden = [str(block["doi_gold_paper"]), str(block["parent_name"]),
                 str(block["parent_sequence"]), *map(str, block["peptide_ids_modified_dropped"])]
    if any(token.casefold() in serialized.casefold() for token in forbidden):
        raise ValueError("Retrieved proposal operations expose a blocked Aurein marker")
    random_a = random_operations(state, 42)
    random_b = random_operations(state, 42)
    if len(random_a) != BASELINE_SIZE or random_a != random_b:
        raise ValueError("Random baseline is not a deterministic 100-slot seed protocol")
    random_proposals, random_candidates = make_proposals(state, random_a, "random")
    if len(random_proposals) != BASELINE_SIZE or any(
        candidate.sequence == candidate.parent for candidate in random_candidates
        if any(op["type"] == CANONICAL for op in candidate.operations)
    ):
        raise ValueError("Random proposal construction failed the sequence integrity check")

    result = {
        "status": "PASSED", "checked_at": now(),
        "canonical_atomic_operations": len(canonical),
        "alanine_structure_checks": len(targets),
        "raw_llm_operation_schema_types": len(operation_schema["oneOf"]),
        "retrieval_proposal_operations": len(retrieved),
        "retrieval_type_coverage": retrieval_meta.get("example_counts", {}),
        "random_fixed_slots": len(random_proposals),
        "random_unique_valid": len(random_candidates),
        "filtered_database_sha256": protocol["filtered_knowledge_sha256"],
        "excluded_heldout_evidence_records": protocol["knowledge_filter_excluded_evidence_record_count"],
        "no_model_api_calls": True,
    }
    write_json(output / "controls-preflight.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def _verify(output: Path) -> dict[str, Any]:
    protocol = read_json(output / "protocol.json")
    if digest(output / "initial-state.json") != protocol["parent_only_task_sha256"]:
        raise ValueError("Frozen task input changed")
    if digest(output / "knowledge/knowledge_manifest.json") != protocol["knowledge_manifest_sha256"]:
        raise ValueError("Filtered knowledge manifest changed")
    if digest(output / "knowledge/filter_manifest.json") != protocol["knowledge_filter_manifest_sha256"]:
        raise ValueError("Knowledge filter audit changed")
    if digest(output / "features/manifest.json") != protocol["feature_manifest_sha256"]:
        raise ValueError("Frozen label-free feature cache changed")
    if digest(Path(protocol["filtered_knowledge_database"])) != protocol["filtered_knowledge_sha256"]:
        raise ValueError("Filtered knowledge database changed")
    for name, expected in protocol["asset_hashes"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Changed Aurein generation asset: {name}")
    for name, expected in protocol["implementation_hashes"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Changed control implementation: {name}")
    for name, expected in protocol["checkpoint_hashes"].items():
        if digest(CASE / name) != expected:
            raise ValueError(f"Changed Aurein holdout checkpoint: {name}")
    source = Path(protocol["source_agent_output"])
    if digest(source / "protocol.json") != protocol["source_agent_protocol_sha256"]:
        raise ValueError("Source Agent protocol changed")
    for seed, expected in protocol["source_agent_state_hashes"].items():
        if digest(source / f"seed{seed}/state.json") != expected:
            raise ValueError(f"Source Agent state seed{seed} changed")
    config = PlannerModelConfig.from_env()
    if config.model != protocol["model"] or api_base_url(config.base_url) != protocol["api_base_url"]:
        raise ValueError("Planner model/API endpoint differs from frozen control protocol")
    return protocol


def _knowledge_provider(output: Path) -> ControlKnowledgeProvider:
    return ControlKnowledgeProvider(
        output / "knowledge/amp_matched_pairs.filtered.sqlite",
        output / "knowledge/knowledge_manifest.json",
    )


def _unique_candidates(candidates: Sequence[Candidate]) -> tuple[Candidate, ...]:
    from generation.combiner import operation_semantic_fingerprint
    selected, seen = [], set()
    for candidate in candidates:
        if not candidate.constraint_check.passed:
            continue
        signature = operation_semantic_fingerprint(list(candidate.operations))
        if signature in seen:
            continue
        seen.add(signature)
        selected.append(candidate)
    return tuple(selected)


def _pad_proposals(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    while len(proposals) < BASELINE_SIZE:
        proposals.append({
            "proposal_index": len(proposals) + 1,
            "raw_operations": None,
            "normalized_operations": None,
            "operation_signature": None,
            "candidate_id": None,
            "status": "NO_CANDIDATE",
            "error": "SEARCH_STOPPED_BEFORE_SLOT_BUDGET",
        })
    if len(proposals) != BASELINE_SIZE:
        raise ValueError(f"Expected exactly 100 proposal slots, got {len(proposals)}")
    return proposals


def _evaluate_pool(output: Path, method: str, seed: int, state: DesignState,
                   candidates: Sequence[Candidate], device: str) -> dict[str, Any]:
    directory = output / method / f"seed{seed}"
    path = directory / "evaluations.json"
    stored = read_json(path, {"evaluations": {}, "tool_call_count": 0})
    values = dict(stored["evaluations"])
    pending = [candidate for candidate in candidates if candidate.id not in values]
    tool = FullModificationScreeningTool(AureinBackend(output, device))
    decision = _evaluation_decision(state)
    for start in range(0, len(pending), BATCH_SIZE):
        batch = tuple(pending[start:start + BATCH_SIZE])
        result = tool.run(ToolContext(state, decision, None, batch))
        for item in result.payload["evaluations"]:
            values[item["candidate_id"]] = dict(item)
        stored = {"evaluations": values, "tool_call_count": int(stored["tool_call_count"]) + 1,
                  "evaluation_timing": "post_proposal_no_feedback"}
        write_json(path, stored)
    if not path.exists():
        stored = {"evaluations": values, "tool_call_count": 0,
                  "evaluation_timing": "post_proposal_no_feedback"}
        write_json(path, stored)
    if set(values) != {candidate.id for candidate in candidates}:
        raise ValueError("Post-hoc evaluation does not match the frozen unique candidate pool")
    return stored


def control_raw_schema(max_edits: int) -> dict[str, Any]:
    from generation.validator import OPERATION_SCHEMA
    from single_agent.model_client import load_local_schema
    schema = _raw_response_schema(max_edits)
    schema["properties"]["candidates"]["items"]["properties"]["operations"]["items"] = load_local_schema(OPERATION_SCHEMA)
    return schema


def _raw_proposals(output: Path, seed: int, state: DesignState, config: PlannerModelConfig):
    from generation.combiner import operation_semantic_fingerprint
    directory = output / "raw_llm" / f"seed{seed}"
    progress_path = directory / "proposal-progress.json"
    progress = read_json(progress_path, {
        "completed_batches": 0,
        "proposals": [],
        "state_fingerprint": state.fingerprint(),
    })
    if progress["state_fingerprint"] != state.fingerprint():
        raise ValueError("Raw-LLM task fingerprint differs from the frozen parent state")
    client = MeteredModelClient(
        create_planner_model_client(config), directory / "model-calls.json",
        purpose="aurein_raw_llm_proposals",
    )
    schema = control_raw_schema(state.task.hard_constraints.max_edits)
    for batch in range(int(progress["completed_batches"]), 5):
        payload = _request_raw_batch(client, state, schema, batch_index=batch)
        raw = payload.get("candidates")
        if not isinstance(raw, list) or len(raw) != BATCH_SIZE:
            raise ProposalBenchmarkError(f"Raw-LLM batch {batch + 1} must contain exactly {BATCH_SIZE} proposals")
        seen = {row["operation_signature"] for row in progress["proposals"] if row.get("operation_signature")}
        for item in raw:
            row = _validate_raw_proposal(
                state, item, proposal_index=len(progress["proposals"]) + 1,
                batch_index=batch + 1, seen_signatures=seen,
            )
            progress["proposals"].append(row)
            if row.get("operation_signature"):
                seen.add(row["operation_signature"])
        progress["completed_batches"] = batch + 1
        write_json(progress_path, progress)
    return progress["proposals"], _raw_unique_candidates(state, progress["proposals"]), client.records


def _make_fixed_pool(output: Path, method: str, seed: int, state: DesignState):
    directory = output / method / f"seed{seed}"
    locked = directory / "locked-pool.json"
    if locked.exists():
        pool = read_json(locked)
        if pool["state_fingerprint"] != state.fingerprint():
            raise ValueError("Frozen pool belongs to a different parent state")
        proposals = pool["proposals"]
        candidates = _raw_unique_candidates(state, proposals)
        return proposals, candidates, pool["generation_metadata"]

    if method == "raw_llm":
        config = replace(PlannerModelConfig.from_env(), seed=seed, temperature=1.0,
                         top_p=1.0, timeout_seconds=300, max_output_tokens=4096)
        proposals, candidates, records = _raw_proposals(output, seed, state, config)
        metadata = {"model_calls": len(records), "batches": 5, "slots_per_batch": 20}
    elif method == "retrieval_only":
        operations, retrieval = retrieval_operations(state, provider=_knowledge_provider(output))
        proposals, candidates = make_proposals(state, operations, method)
        proposals = [dict(item) for item in proposals]
        metadata = {"model_calls": 0, "retrieval": retrieval}
    elif method == "random":
        operations = random_operations(state, seed)
        proposals, candidates = make_proposals(state, operations, method)
        proposals = [dict(item) for item in proposals]
        metadata = {"model_calls": 0, "seed": seed}
    else:
        raise ValueError(f"Method does not create a fixed proposal pool: {method}")

    proposals = _pad_proposals(proposals)
    write_json(locked, {
        "locked_at": now(), "method": method, "seed": seed,
        "state_fingerprint": state.fingerprint(),
        "proposals": proposals, "generation_metadata": metadata,
    })
    return proposals, candidates, metadata


def _run_no_evaluator(output: Path, seed: int, device: str) -> dict[str, Any]:
    directory = output / "no_evaluator" / f"seed{seed}"
    checkpoint = directory / "state.json"
    state = StateStore.load(checkpoint if checkpoint.exists() else output / "initial-state.json")
    StateStore.save(checkpoint, state)
    protocol = read_json(output / "protocol.json")
    config = replace(PlannerModelConfig.from_env(), model=protocol["model"], seed=seed,
                     temperature=1.0, top_p=1.0, timeout_seconds=300,
                     max_output_tokens=protocol["max_output_tokens"])
    os.environ["AMP_PLANNER_SEED"] = str(seed)
    client = AuditedPlannerClient(config, directory / "model-calls.json",
                                  recover_json_preamble=True, http_retry_limit=0,
                                  timeout_retry_limit=1)
    client.records = read_json(directory / "model-calls.json", [])
    parsimony_mode = bool(protocol.get("parsimony_mode", False))
    reasoner = NoEvaluatorReasoner(
        client,
        config=LLMReasonerConfig(
            max_attempts=3,
            schema_hint=parsimony_mode,
            policy_hint=parsimony_mode,
            parsimony_prompt=parsimony_mode,
        ),
        unrestricted_actions=parsimony_mode,
    )
    reasoner.SYSTEM_PROMPT += (
        "\nCanonical substitutions are executable in this task: any position may change to "
        "any other standard amino acid. The construction tool compiles the variant sequence "
        "and inherited C-terminal amidation. Do not request or infer evaluator feedback."
    )
    if parsimony_mode:
        planner_config = PlannerConfig(
            diversity_threshold=0.30, max_uncertainty=1.0, stagnation_limit=50,
            generate_budget=20, refine_budget=15, diversify_budget=20,
            parsimony_mode=True, single_edit_min_slots=70,
            edit_complexity_penalty=0.08, refine_min_delta=0.05,
        )
        budget_config = DynamicBudgetConfig(
            parsimony_mode=True, single_edit_min_slots=70, edit_complexity_penalty=0.08,
        )
    else:
        planner_config = PlannerConfig(
            diversity_threshold=0.30, max_uncertainty=1.0, stagnation_limit=50,
            generate_budget=20, refine_budget=20, diversify_budget=20,
        )
        budget_config = None
    planner = AuditedHybridPlanner(
        reasoner,
        policy_controller=NoEvaluatorPolicyController(
            planner_config,
            unrestricted_actions=parsimony_mode,
        ),
    )
    provider = _knowledge_provider(output)
    registry = AmpToolRegistry((
        SequenceAnalysisTool(),
        MatchedPairKnowledgeTool(provider=provider),
        CandidateGenerationTool(budget_config=budget_config),
        ConstraintCheckingTool(),
        NoEvaluatorScreeningTool(),
    ))
    executor = AgentExecutor(tool_registry=registry)
    report_path = directory / "run-report.json"
    previous = read_json(report_path, {})
    report = {
        "status": "RUNNING", "method": "no_evaluator", "seed": seed,
        "attempt": previous.get("attempt", 1),
        "started_at": previous.get("started_at", now()),
        "pid": os.getpid(), "device": device,
        "feedback_suppressed": True,
    }
    write_json(report_path, report)
    while state.search.budget.remaining_iterations > 0:
        slots = _agent_proposal_slot_count(state)
        if slots >= BASELINE_SIZE:
            break
        decision = planner.plan(state)
        if decision.action in {PlannerAction.GENERATE, PlannerAction.REFINE, PlannerAction.DIVERSIFY}:
            decision = replace(decision, generation_budget=min(decision.generation_budget, BASELINE_SIZE - slots))
        execution = executor.execute(state, decision, checkpoint_path=checkpoint)
        state = execution.state
        progress = {
            "updated_at": now(), "iteration": state.search.iteration,
            "proposal_slots": _agent_proposal_slot_count(state),
            "unique_valid": sum(candidate.constraint_check.passed for candidate in state.candidates.candidates),
            "evaluated_during_search": sum(candidate.external_evaluation is not None for candidate in state.candidates.candidates),
            "tool_calls_remaining": state.search.budget.tool_calls_remaining,
        }
        write_json(directory / "progress.json", progress)
        if execution.terminal:
            break
    proposals = _pad_proposals(_agent_proposals(state))
    candidates = _unique_candidates(state.candidates.candidates)
    pool_path = directory / "locked-pool.json"
    if not pool_path.exists():
        write_json(pool_path, {
            "locked_at": now(), "method": "no_evaluator", "seed": seed,
            "state_fingerprint": state.fingerprint(),
            "proposals": proposals,
            "generation_metadata": {"model_calls": len(client.records), "feedback_suppressed": True},
        })
    evaluations = _evaluate_pool(output, "no_evaluator", seed, state, candidates, device)
    calls = sum(item.tool == "evaluate_candidates" for item in state.memory.tool_history)
    result = _result_row(
        "no_evaluator", seed, proposals, candidates, evaluations["evaluations"],
        model_calls=len(client.records), search_tool_calls=len(state.memory.tool_history),
        suppressed_evaluator_calls=calls,
        posthoc_evaluation_batches=evaluations["tool_call_count"],
        stop_reason="PROPOSAL_BUDGET" if _agent_proposal_slot_count(state) >= 100 else "ITERATION_OR_POLICY_LIMIT",
    )
    result["consumed_proposal_slots"] = _agent_proposal_slot_count(state)
    result["planner_iterations"] = state.search.iteration
    result["actual_search_tool_calls"] = len(state.memory.tool_history) - calls
    result["posthoc_pool_sha256"] = digest(pool_path)
    write_json(directory / "result.json", result)
    report.update(result)
    report.update(status="COMPLETED", finished_at=now())
    write_json(report_path, report)
    write_json(directory / f"attempt-{report['attempt']}.json", report)
    return result


def _result_row(method: str, seed: int, proposals: Sequence[Mapping[str, Any]],
                candidates: Sequence[Candidate], evaluations: Mapping[str, Mapping[str, Any]],
                **metadata: Any) -> dict[str, Any]:
    return {
        "status": "COMPLETED",
        "method": method,
        "seed": seed,
        "proposal_slots": len(proposals),
        "valid_proposal_count": sum(str(row.get("status", "")).startswith("VALID_") for row in proposals),
        "unique_valid": len(candidates),
        "invalid_proposals": sum(row.get("status") == "INVALID" for row in proposals),
        "duplicate_proposals": sum(row.get("status") == "VALID_DUPLICATE" for row in proposals),
        "unfilled_slots": sum(row.get("status") == "NO_CANDIDATE" for row in proposals),
        "posthoc_evaluated": len(evaluations),
        "predicted_improve": sum(bool(value["qualified"]) for value in evaluations.values()),
        "unique_valid_yield_pct": float(len(candidates)),
        "strict_improve_yield_pct": float(sum(bool(value["qualified"]) for value in evaluations.values())),
        "improve_over_valid_pct": 100.0 * sum(bool(value["qualified"]) for value in evaluations.values()) / len(candidates) if candidates else None,
        "model_calls": metadata.get("model_calls", 0),
        "search_tool_calls": metadata.get("search_tool_calls", 0),
        "suppressed_evaluator_calls": metadata.get("suppressed_evaluator_calls", 0),
        "posthoc_evaluation_batches": metadata.get("posthoc_evaluation_batches", 0),
        "stop_reason": metadata.get("stop_reason", "PROPOSAL_BUDGET"),
    }


def _run_fixed_method(output: Path, method: str, seed: int, device: str) -> dict[str, Any]:
    directory = output / method / f"seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    if result_path.is_file():
        result = read_json(result_path)
        if result.get("method") == method and result.get("seed") == seed:
            return result
    state = initial_state(output)
    proposals, candidates, metadata = _make_fixed_pool(output, method, seed, state)
    write_json(directory / "progress.json", {
        "status": "EVALUATING", "method": method, "seed": seed,
        "candidate_count": len(candidates), "pool_sha256": digest(directory / "locked-pool.json"),
        "updated_at": now(),
    })
    evaluation = _evaluate_pool(output, method, seed, state, candidates, device)
    result = _result_row(
        method, seed, proposals, candidates, evaluation["evaluations"],
        model_calls=metadata.get("model_calls", 0),
        search_tool_calls=metadata.get("retrieval", {}).get("retrieval_tool_calls", 0),
        posthoc_evaluation_batches=evaluation["tool_call_count"],
        stop_reason="100_FIXED_SLOTS",
    )
    result["generation_metadata"] = metadata
    result["pool_sha256"] = digest(directory / "locked-pool.json")
    write_json(result_path, result)
    write_json(directory / "progress.json", {**result, "updated_at": now()})
    return result


def worker(output: Path, method: str, seed: int, device: str) -> dict[str, Any]:
    protocol = _verify(output)
    if method not in METHODS or seed not in SEEDS:
        raise ValueError("Unexpected method/seed")
    directory = output / method / f"seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    previous = read_json(directory / "run-report.json", {})
    report = {
        "status": "RUNNING", "method": method, "seed": seed, "device": device,
        "attempt": int(previous.get("attempt", 0)) + 1, "started_at": previous.get("started_at", now()),
        "pid": os.getpid(),
    }
    write_json(directory / "run-report.json", report)
    try:
        result = (_run_no_evaluator(output, seed, device) if method == "no_evaluator"
                  else _run_fixed_method(output, method, seed, device))
        report.update(result)
        report.update(status="COMPLETED", finished_at=now())
        write_json(directory / "run-report.json", report)
        return report
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:2500]
        report.update(status="FAILED", error=error, failure_type=failure_type(error), finished_at=now())
        write_json(directory / "run-report.json", report)
        raise


def _phase_status(output: Path, method: str) -> dict[str, Any]:
    runs = []
    for seed in SEEDS:
        report = read_json(output / method / f"seed{seed}/run-report.json", {"status": "PENDING", "seed": seed})
        progress = read_json(output / method / f"seed{seed}/progress.json", {})
        if report.get("status") == "RUNNING":
            report = {**report, **progress, "status": "RUNNING"}
        runs.append(report)
    result = {
        "updated_at": now(), "method": method, "required": len(SEEDS),
        "status_counts": dict(Counter(item.get("status", "PENDING") for item in runs)),
        "runs": runs,
    }
    write_json(output / method / "status.json", result)
    return result


def _run_phase(output: Path, method: str, requested_parallelism: int, events: list[dict[str, Any]]) -> None:
    active: dict[int, tuple[subprocess.Popen, Any]] = {}
    pending = deque(SEEDS)
    attempts = Counter()
    failures: list[int] = []
    limit = min(10, requested_parallelism)
    try:
        while pending or active:
            while pending and len(active) < limit:
                seed = pending.popleft()
                if read_json(output / method / f"seed{seed}/run-report.json", {}).get("status") == "COMPLETED":
                    continue
                attempts[seed] += 1
                directory = output / method / f"seed{seed}"
                directory.mkdir(parents=True, exist_ok=True)
                log = (directory / "worker.log").open("a")
                device = f"cuda:{(seed - 42) % 2}"
                process = subprocess.Popen(
                    [sys.executable, "-u", "-m", "experiments.aurein_generation.comparisons",
                     "worker", "--output-root", str(output), "--method", method,
                     "--seed", str(seed), "--device", device],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                )
                active[seed] = (process, log)
                events.append({"event": "SEED_START", "method": method, "seed": seed,
                               "pid": process.pid, "device": device, "timestamp": now(),
                               "parallelism": limit})
                print(f"START {method} seed{seed} pid={process.pid} {device}", flush=True)
            for seed, (process, log) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del active[seed]
                report = read_json(output / method / f"seed{seed}/run-report.json", {})
                if report.get("status") != "COMPLETED":
                    error = report.get("error", f"worker exit {code}")
                    kind = report.get("failure_type", failure_type(error))
                    if kind == "CREDENTIAL_OR_CREDIT":
                        raise RuntimeError(f"API credentials/credits failed at {method}/seed{seed}: {error}")
                    if kind == "RESOURCE_OR_TRANSPORT" and attempts[seed] < 4:
                        old = limit
                        limit = next((value for value in (6, 3, 1) if value < limit), 1)
                        pending.append(seed)
                        events.append({"event": "REDUCE_PARALLELISM", "method": method, "seed": seed,
                                       "from": old, "to": limit, "error": error, "timestamp": now()})
                        print(f"REDUCE {method} parallelism {old}->{limit}; resume seed{seed}", flush=True)
                    else:
                        failures.append(seed)
                else:
                    print(f"FINISH {method} seed{seed}: valid={report.get('unique_valid')} "
                          f"improve={report.get('predicted_improve')}", flush=True)
            phase = _phase_status(output, method)
            write_json(output / "scheduler.json", {
                "status": "RUNNING", "current_method": method, "parallelism": limit,
                "active_seeds": sorted(active), "completed_methods": [
                    item["method"] for item in events if item.get("event") == "METHOD_COMPLETED"],
                "events": events, "phase_status": phase["status_counts"], "updated_at": now(),
            })
            if pending or active:
                time.sleep(2)
        if failures:
            events.append({"event": "METHOD_FAILED", "method": method, "seeds": failures, "timestamp": now()})
            raise RuntimeError(f"Method {method} failed for seeds {failures}; later methods were not started")
        status = _phase_status(output, method)
        if status["status_counts"] != {"COMPLETED": 10}:
            raise RuntimeError(f"Method barrier failed for {method}: {status['status_counts']}")
        events.append({"event": "METHOD_COMPLETED", "method": method, "timestamp": now()})
        write_json(output / "scheduler.json", {
            "status": "RUNNING", "current_method": None,
            "completed_methods": [item["method"] for item in events if item.get("event") == "METHOD_COMPLETED"],
            "events": events, "updated_at": now(),
        })

    finally:
        for process, log in active.values():
            if process.poll() is None:
                process.terminate()
        for process, log in active.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            log.close()


def run_all(output: Path, parallelism: int = 10) -> None:
    if parallelism != 10:
        raise ValueError("The user-requested protocol requires exactly ten concurrent seeds per method")
    _verify(output)
    preflight = read_json(output / "controls-preflight.json", {})
    if preflight.get("status") != "PASSED":
        raise ValueError("Passing Aurein control preflight is required")
    lock_path = output / ".scheduler.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        import fcntl
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Aurein controls scheduler is already running") from exc
        events = read_json(output / "scheduler.json", {}).get("events", [])
        try:
            for method in METHODS:
                if method in [item.get("method") for item in events if item.get("event") == "METHOD_COMPLETED"]:
                    continue
                events.append({"event": "METHOD_START", "method": method, "timestamp": now(), "parallelism": 10})
                write_json(output / "scheduler.json", {
                    "status": "RUNNING", "current_method": method,
                    "completed_methods": [item["method"] for item in events if item.get("event") == "METHOD_COMPLETED"],
                    "events": events, "updated_at": now(),
                })
                _run_phase(output, method, 10, events)
            write_json(output / "scheduler.json", {
                "status": "COMPLETED", "current_method": None,
                "completed_methods": list(METHODS), "events": events, "updated_at": now(),
            })
            report(output)
        except BaseException as exc:
            for event in events:
                if event.get("event") == "METHOD_START" and not any(
                    done.get("event") == "METHOD_COMPLETED" and done.get("method") == event.get("method")
                    for done in events[events.index(event) + 1:]
                ):
                    event["error"] = f"{type(exc).__name__}: {exc}"[:1000]
            write_json(output / "scheduler.json", {
                "status": "FAILED", "current_method": read_json(output / "scheduler.json", {}).get("current_method"),
                "completed_methods": [item["method"] for item in events if item.get("event") == "METHOD_COMPLETED"],
                "events": events, "error": f"{type(exc).__name__}: {exc}"[:1500], "updated_at": now(),
            })
            raise


def status(output: Path) -> dict[str, Any]:
    scheduler = read_json(output / "scheduler.json", {"status": "NOT_STARTED", "current_method": None})
    phases = {method: _phase_status(output, method)["status_counts"] for method in METHODS}
    result = {**scheduler, "phases": phases, "updated_at": now()}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def report(output: Path) -> dict[str, Any]:
    import csv
    import statistics
    scheduler = read_json(output / "scheduler.json", {})
    if scheduler.get("status") != "COMPLETED":
        raise ValueError("All four 10-seed phases must finish before final Aurein comparison")
    with (CASE / "gold/entero11.csv").open(newline="", encoding="utf-8") as stream:
        gold = list(csv.DictReader(stream))
    gold_specs = [(row["modified_sequence"], json.loads(row["operations_json"])) for row in gold]
    all_rows = []

    feedback = output / "source-agent"
    if not feedback.exists():
        source = Path(read_json(output / "protocol.json")["source_agent_output"])
    else:
        source = feedback.resolve()
    for seed in SEEDS:
        state = StateStore.load(source / f"seed{seed}/state.json")
        candidates = _unique_candidates(state.candidates.candidates)
        evaluations = {candidate.id: {
            "qualified": bool(candidate.external_evaluation and candidate.external_evaluation.qualified),
        } for candidate in candidates}
        all_rows.append(_measure_run("full_agent", seed, candidates, evaluations, 100))

    for method in METHODS:
        for seed in SEEDS:
            directory = output / method / f"seed{seed}"
            state = initial_state(output)
            proposals, candidates, _ = _load_method_pool_or_state(output, method, seed, state)
            evaluations = read_json(directory / "evaluations.json")["evaluations"]
            all_rows.append(_measure_run(method, seed, candidates, evaluations, len(proposals), gold_specs))

    # Attach exact hits for the feedback rows using the same post-run-only target audit.
    for row in all_rows:
        if row.get("literature_hits") is None:
            method, seed = row["method"], row["seed"]
            if method == "full_agent":
                state = StateStore.load(source / f"seed{seed}/state.json")
                candidates = _unique_candidates(state.candidates.candidates)
            else:
                state = initial_state(output)
                _, candidates, _ = _load_method_pool_or_state(output, method, seed, state)
            hits = _exact_literature_hits(candidates, gold_specs)
            row["literature_hits"] = hits
            row["literature_recall_count"] = len(hits)
            row["literature_recall_pct"] = 100.0 * len(hits) / len(gold_specs)

    csv_path = output / "per_seed_results.csv"
    fields = ["method", "seed", "proposal_slots", "unique_valid", "unique_valid_yield_pct",
              "predicted_improve", "strict_improve_yield_pct", "improve_over_valid_pct",
              "posthoc_evaluated", "literature_recall_count", "literature_recall_pct", "literature_hits"]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({**row, "literature_hits": ";".join(row.get("literature_hits", []))})

    methods = ("full_agent", *METHODS)
    summaries = {}
    for method in methods:
        selected = [row for row in all_rows if row["method"] == method]
        summaries[method] = {"runs": len(selected)}
        for field in ("unique_valid", "unique_valid_yield_pct", "predicted_improve",
                      "strict_improve_yield_pct", "improve_over_valid_pct", "literature_recall_count",
                      "literature_recall_pct"):
            values = [row[field] for row in selected if row.get(field) is not None]
            summaries[method][field + "_mean"] = statistics.fmean(values) if values else None
            summaries[method][field + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
    result = {
        "protocol": read_json(output / "protocol.json"),
        "metric_definitions": {
            "unique_valid_yield_pct": "unique valid candidates / 100 planned slots",
            "strict_improve_yield_pct": "post-hoc five-fold predicted improve candidates / 100 planned slots",
            "improve_over_valid_pct": "post-hoc predicted improve / unique valid candidates",
            "literature_recall": "exact modified sequence plus exactly one canonical substitution at the gold position / 11 targets",
        },
        "aggregates": summaries,
        "runs": all_rows,
        "note": "Predicted improve is a frozen-model direction, not experimental MIC; literature matching is post-search.",
    }
    write_json(output / "results.json", result)
    lines = [
        "# Aurein 1.2：完整 Agent 与四种对照", "",
        "每种方法 seed 42–51（10 次），数值为跨种子均值 ± 样本标准差。四种对照按 No-evaluator → Raw-LLM → Retrieval-only → Random 串行分阶段；每阶段10个种子并行。", "",
        "Unique-valid yield 与 Strict-improve yield 分母均为100个计划槽；Improve / valid 以去重有效候选为分母。严格改善仅为专用冻结模型的事后预测。文献结构按序列及精确替换操作在搜索后匹配。", "",
        "| 方法 | 完成种子 | Unique valid | Unique-valid yield (%) | Strict-improve yield (%) | Improve / valid (%) | 文献结构召回 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {"full_agent": "完整 Agent", "no_evaluator": "No-evaluator", "raw_llm": "直接 LLM 提案",
              "retrieval_only": "仅检索", "random": "随机修饰"}
    for method in methods:
        s = summaries[method]
        def fmt(name):
            m, sd = s.get(name + "_mean"), s.get(name + "_sd")
            if m is None:
                return "—"
            text = f"{m:.1f} ± {sd:.1f}" if sd is not None else f"{m:.1f}"
            best = max(item[name + "_mean"] for item in summaries.values() if item.get(name + "_mean") is not None)
            return f"**{text}**" if m == best else text
        recall = f"{fmt('literature_recall_count')} / 11"
        lines.append(f"| {labels[method]} | {s['runs']}/10 | {fmt('unique_valid')} | {fmt('unique_valid_yield_pct')} | {fmt('strict_improve_yield_pct')} | {fmt('improve_over_valid_pct')} | {recall} |")
    lines += ["", "## 协议说明", "",
              "No-evaluator 搜索期间屏蔽全部评分结果，仅在提案停止后统一评分。其余三组在锁定100个提案槽后，用同一 Aurein 专用五折模型事后评分。检索库在运行前排除了母肽、Ala 变体、holdout ID及其关联记录。仅检索为确定性方法，10个种子不代表10次独立随机采样。", "",
              "10个种子是同一个母肽的规划重复，并非10个独立生物样本。预测改善不等于实测MIC改善。", ""]
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def _measure_run(method: str, seed: int, candidates: Sequence[Candidate],
                 evaluations: Mapping[str, Mapping[str, Any]], slots: int,
                 gold_specs: Sequence[tuple[str, list[dict[str, Any]]]] | None = None) -> dict[str, Any]:
    predicted = sum(bool(item.get("qualified")) for item in evaluations.values())
    return {
        "method": method, "seed": seed, "proposal_slots": slots,
        "unique_valid": len(candidates), "unique_valid_yield_pct": 100.0 * len(candidates) / 100,
        "predicted_improve": predicted, "strict_improve_yield_pct": 100.0 * predicted / 100,
        "improve_over_valid_pct": 100.0 * predicted / len(candidates) if candidates else None,
        "posthoc_evaluated": len(evaluations),
        "literature_hits": None,
    }


def _exact_literature_hits(candidates: Sequence[Candidate], gold_specs: Sequence[tuple[str, list[dict[str, Any]]]]) -> list[str]:
    hits = []
    for sequence, operation in gold_specs:
        if any(candidate.sequence == sequence and list(candidate.operations) == operation for candidate in candidates):
            name = next((f"{item['from_residue']}{item['position']}{item['to_residue']}"
                         for item in operation), "unknown")
            hits.append(name)
    return hits


def _load_method_pool_or_state(output: Path, method: str, seed: int, state: DesignState):
    directory = output / method / f"seed{seed}"
    if method == "no_evaluator":
        result_path = directory / "result.json"
        result = read_json(result_path)
        final_state = StateStore.load(directory / "state.json")
        candidates = _unique_candidates(final_state.candidates.candidates)
        proposals = read_json(directory / "locked-pool.json")["proposals"]
        return proposals, candidates, result
    pool = read_json(directory / "locked-pool.json")
    proposals = pool["proposals"]
    candidates = _raw_unique_candidates(state, proposals)
    return proposals, candidates, pool.get("generation_metadata", {})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "preflight", "worker", "run", "all", "status", "report"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-agent-output", type=Path, default=SOURCE_OUTPUT)
    parser.add_argument("--parallel", type=int, default=10)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    output = args.output_root.resolve()
    if args.command == "prepare":
        prepare(output, args.source_agent_output.resolve())
    elif args.command == "preflight":
        prepare(output, args.source_agent_output.resolve())
        preflight(output)
    elif args.command == "worker":
        worker(output, args.method, args.seed, args.device)
    elif args.command in {"run", "all"}:
        import signal
        def terminate(signum, frame):
            raise KeyboardInterrupt("Aurein controls scheduler terminated")
        signal.signal(signal.SIGTERM, terminate)
        if args.command == "all":
            prepare(output, args.source_agent_output.resolve())
        if not (output / "controls-preflight.json").is_file():
            preflight(output)
        run_all(output, args.parallel)
    elif args.command == "status":
        status(output)
    elif args.command == "report":
        report(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
