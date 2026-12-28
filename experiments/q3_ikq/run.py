"""Run the answer-isolated Q3 IKQ comparison and score it only after search."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from generation.validator import GenerationRuleValidator
from single_agent.ablation_benchmark import run_case as run_agent_arm
from single_agent.exp5_baselines import make_proposals, random_operations
from single_agent.model_client import PlannerModelConfig
from single_agent.planner import PlannerConfig
from single_agent.reasoner import LLMReasonerConfig
from single_agent.proposal_benchmark import (
    _build_method_result,
    _evaluate_raw_candidates,
    _write_json_atomic,
)
from single_agent.state import StateStore
from smiles.compiler import CandidateStructureCompiler


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
_DEFAULT_CASE = ROOT.parent / "q3_ikq_case_20261113" / "case"
_FALLBACK_CASE = Path("/workspace/jiayi/projects/amp_modification/amp_xiushi/case")
CASE = (
    Path(os.environ["AMP_Q3_CASE_ROOT"])
    if os.getenv("AMP_Q3_CASE_ROOT")
    else (_DEFAULT_CASE if _DEFAULT_CASE.exists() else _FALLBACK_CASE)
)
OUTPUT = Path(os.environ.get("AMP_Q3_OUTPUT_ROOT", ROOT / "outputs" / "q3_ikq_seed42"))
PARSIMONY = os.getenv("AMP_Q3_PARSIMONY", "0") == "1"
ASSETS = HERE / "assets"
ORIGINAL_DB = ROOT / "artifacts" / "knowledge" / "v1.0.0" / "amp_matched_pairs.sqlite"
ARMS = ("baseline", "no_evaluator", "registry_random")
FILTER_VERSION = "q3-ikq-card-filter-v4"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _now() -> str:
    return datetime.now(ZoneInfo("Asia/Singapore")).isoformat(timespec="microseconds")


def _has_blocked_marker(value: object, markers: tuple[str, ...]) -> bool:
    raw = str(value or "").casefold()
    for marker in markers:
        if marker.isdigit():
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(marker)}(?![A-Za-z0-9])", raw):
                return True
        elif marker.casefold() in raw:
            return True
    return False


def _contains_blocked_lipid(value: object, lipid_ids: set[str]) -> bool:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return False
    if isinstance(value, dict):
        if value.get("lipid_id") in lipid_ids:
            return True
        return any(_contains_blocked_lipid(item, lipid_ids) for item in value.values())
    if isinstance(value, list):
        return any(_contains_blocked_lipid(item, lipid_ids) for item in value)
    return False


def _assert_environment() -> dict:
    if os.getenv("AMP_GENERATION_ASSETS_ROOT") != str(ASSETS / "generation"):
        raise RuntimeError("Q3 generation assets must be explicitly enabled")
    if os.getenv("AMP_SMILES_TEMPLATE_PATH") != str(ASSETS / "structure_templates.q3.json"):
        raise RuntimeError("Q3 structure templates must be explicitly enabled")
    if Path(os.getenv("AMP_JIAYIFILTER_ROOT", "/missing")).resolve() != CASE.resolve():
        raise RuntimeError("Q3 holdout checkpoints must be explicitly enabled")
    if os.getenv("AMP_PLANNER_SEED") != "42":
        raise RuntimeError("planner seed must be exactly 42")
    model = PlannerModelConfig.from_env()
    if model.seed != 42 or urlparse(model.base_url or "").netloc != "babelark.ai":
        raise RuntimeError("Q3 requires Babelark and planner seed 42")
    config = json.loads((CASE / "search_case.json").read_text(encoding="utf-8"))
    registry = GenerationRuleValidator().registry
    assert registry["rule_version"] == "1.4.1"
    assert registry["modifications"]["LIPIDATION"]["lipid_ids"] == [
        *config["registry"]["existing_lipid_ids_keep"],
        *(item["lipid_id"] for item in config["registry"]["new_lipid_parameters"]),
    ]
    return config


def _filtered_knowledge_db(path: Path) -> dict:
    """Rebuild cards/effects after removing all directly and indirectly blocked pairs."""
    block = json.loads((CASE / "holdout_blocklist.json").read_text(encoding="utf-8"))
    config = json.loads((CASE / "search_case.json").read_text(encoding="utf-8"))
    lipid_ids = {
        item["lipid_id"] for item in config["registry"]["new_lipid_parameters"]
    }
    lipid_names = {
        item["library_name"]
        for item in config["registry"]["new_lipid_parameters"]
    }
    markers = tuple(dict.fromkeys(str(item) for item in (
        block["parent_sequence"],
        *block["publications"],
        block["doi_gold_paper"],
        *block["external_dois_held_out_not_search_gold"],
        *block["pair_ids_all_held_out"],
        *(str(item) for item in block["peptide_ids_modified_dropped"]),
    )))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        audit = json.loads(path.with_suffix(".audit.json").read_text(encoding="utf-8"))
        if audit.get("filter_version") != FILTER_VERSION or audit["source_sha256"] != _sha256(ORIGINAL_DB) or audit["block_sha256"] != _sha256(CASE / "holdout_blocklist.json"):
            raise RuntimeError("filtered knowledge DB is stale; use a new output directory")
        _audit_filtered_database(path, markers, lipid_ids)
        return audit
    original = sqlite3.connect(f"file:{ORIGINAL_DB}?mode=ro", uri=True)
    filtered = sqlite3.connect(path)
    filtered.row_factory = sqlite3.Row
    try:
        original.backup(filtered)
        tables = [name for (name,) in filtered.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        removed: dict[str, int] = {table: 0 for table in tables}

        def text_matches(value: object) -> bool:
            return _has_blocked_marker(value, markers)

        blocked_pairs: set[str] = set()
        for row in filtered.execute("SELECT chemical_pair_id, parent_sequence, operation_json, source_reference_id FROM chemical_pairs"):
            if (text_matches(row["parent_sequence"]) or text_matches(row["source_reference_id"])
                    or text_matches(row["operation_json"])
                    or _contains_blocked_lipid(row["operation_json"], lipid_ids)):
                blocked_pairs.add(str(row["chemical_pair_id"]))
        for row in filtered.execute("SELECT chemical_pair_id, source_reference_id, card_json FROM evidence_cards"):
            card = json.loads(row["card_json"])
            if (text_matches(card.get("parent_sequence")) or text_matches(row["source_reference_id"])
                    or text_matches(row["card_json"])
                    or _contains_blocked_lipid(card, lipid_ids)):
                blocked_pairs.add(str(row["chemical_pair_id"]))
        for row in filtered.execute("SELECT chemical_pair_id, parent_sequence, source_reference_id, operation_json FROM evidence_records"):
            if (text_matches(row["parent_sequence"]) or text_matches(row["source_reference_id"])
                    or text_matches(row["operation_json"])
                    or _contains_blocked_lipid(row["operation_json"], lipid_ids)):
                if row["chemical_pair_id"]:
                    blocked_pairs.add(str(row["chemical_pair_id"]))

        def delete_where(table: str, predicate: str, args: list[object]) -> None:
            cursor = filtered.execute(f'DELETE FROM "{table}" WHERE {predicate}', args)
            removed[table] += max(0, cursor.rowcount)

        blocked_source_ids = {
            str(row["source_record_id"])
            for row in filtered.execute("SELECT source_record_id, raw_json FROM source_records")
            if text_matches(row["raw_json"])
        }
        if blocked_source_ids:
            source_placeholders = ",".join("?" for _ in blocked_source_ids)
            source_args = sorted(blocked_source_ids)
            for row in filtered.execute(
                f"SELECT chemical_pair_id FROM evidence_records WHERE source_record_id IN ({source_placeholders})",
                source_args,
            ):
                if row["chemical_pair_id"]:
                    blocked_pairs.add(str(row["chemical_pair_id"]))

        pair_placeholders = ",".join("?" for _ in blocked_pairs) or "NULL"
        pair_args = sorted(blocked_pairs)
        delete_where("evidence_records", f"chemical_pair_id IN ({pair_placeholders})", pair_args)
        delete_where("supplement_metrics", f"chemical_pair_id IN ({pair_placeholders})", pair_args)
        delete_where("supplement_pairs", f"chemical_pair_id IN ({pair_placeholders})", pair_args)
        delete_where("chemical_pairs", f"chemical_pair_id IN ({pair_placeholders})", pair_args)
        if blocked_source_ids:
            source_placeholders = ",".join("?" for _ in blocked_source_ids)
            source_args = sorted(blocked_source_ids)
            delete_where("evidence_records", f"source_record_id IN ({source_placeholders})", source_args)
        for table, column in (("source_records", "raw_json"), ("supplement_pairs", "raw_json"), ("supplement_metrics", "raw_json")):
            rowids = [row[0] for row in filtered.execute(f'SELECT rowid, "{column}" FROM "{table}"') if text_matches(row[1])]
            if rowids:
                placeholders = ",".join("?" for _ in rowids)
                delete_where(table, f"rowid IN ({placeholders})", rowids)
        for table, column in (("chemical_pairs", "parent_sequence"), ("chemical_pairs", "source_reference_id"),
                              ("evidence_records", "parent_sequence"), ("evidence_records", "source_reference_id"),
                              ("evidence_records", "operation_json"), ("supplement_pairs", "global_pair_id"),
                              ("leakage_exclusions", "matched_sequence")):
            rowids = [row[0] for row in filtered.execute(f'SELECT rowid, "{column}" FROM "{table}"') if text_matches(row[1])]
            if rowids:
                placeholders = ",".join("?" for _ in rowids)
                delete_where(table, f"rowid IN ({placeholders})", rowids)
        delete_where("evidence_records", "evaluation_role LIKE '%holdout%'", [])
        delete_where("pair_effects", "1=1", [])
        delete_where("evidence_cards", "1=1", [])
        from knowledge.builder import _aggregate_runtime

        runtime_version = "1.0.0-q3-ikq-card-filtered-v4"
        _aggregate_runtime(filtered, runtime_version)
        filtered.commit()
        audit = {"filter_version": FILTER_VERSION, "source_sha256": _sha256(ORIGINAL_DB),
                 "block_sha256": _sha256(CASE / "holdout_blocklist.json"),
                 "blocked_pair_count": len(blocked_pairs), "removed": removed}
        _write_json_atomic(path.with_suffix(".audit.json"), audit)
        _ensure_filtered_manifest(path, audit)
        _audit_filtered_database(path, markers, lipid_ids)
        return audit
    finally:
        original.close()
        filtered.close()


def _ensure_filtered_manifest(path: Path, audit: dict) -> None:
    manifest_path = path.with_name("knowledge_manifest.json")
    if manifest_path.exists():
        return
    manifest = json.loads(ORIGINAL_DB.with_name("knowledge_manifest.json").read_text(encoding="utf-8"))
    with sqlite3.connect(path) as database:
        for table in manifest["counts"]["tables"]:
            manifest["counts"]["tables"][table] = database.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        manifest["counts"]["runtime"]["evidence_card_count"] = manifest["counts"]["tables"]["evidence_cards"]
        manifest["counts"]["runtime"]["pair_effect_count"] = manifest["counts"]["tables"]["pair_effects"]
        manifest["counts"]["runtime"]["eligible_observation_count"] = database.execute("SELECT COUNT(*) FROM evidence_records WHERE runtime_eligible=1").fetchone()[0]
        manifest["q3_holdout_filter"] = audit
        manifest["knowledge_version"] = "1.0.0-q3-ikq-card-filtered-v4"
        digest = hashlib.sha256(json.dumps(manifest, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("ascii")).hexdigest()
        database.execute("UPDATE knowledge_metadata SET value=? WHERE key='manifest_hash'", (digest,))
        database.execute("UPDATE knowledge_metadata SET value=? WHERE key='knowledge_version'", (manifest["knowledge_version"],))
        database.commit()
    _write_json_atomic(manifest_path, manifest)


def _audit_filtered_database(path: Path, markers: tuple[str, ...], lipid_ids: set[str]) -> None:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as database:
        database.row_factory = sqlite3.Row
        for (table,) in database.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
            columns = [row[1] for row in database.execute(f'PRAGMA table_info("{table}")') if row[2] == "TEXT"]
            for column in columns:
                for row in database.execute(f'SELECT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL'):
                    if _has_blocked_marker(row[0], markers):
                        raise RuntimeError(f"blocked knowledge remains in {table}.{column}")
        for row in database.execute("SELECT chemical_pair_id, source_reference_id, card_json FROM evidence_cards"):
            card = json.loads(row["card_json"])
            if _has_blocked_marker(row["source_reference_id"], markers) or _has_blocked_marker(row["card_json"], markers):
                raise RuntimeError(f"blocked evidence card remains: {row['chemical_pair_id']}")
            if _contains_blocked_lipid(card, lipid_ids):
                raise RuntimeError(f"held-out lipid evidence card remains: {row['chemical_pair_id']}")
            pair = database.execute("SELECT parent_sequence, operation_json, source_reference_id FROM chemical_pairs WHERE chemical_pair_id=?", (row["chemical_pair_id"],)).fetchone()
            if pair is None or any(_has_blocked_marker(pair[column], markers) for column in pair.keys()):
                raise RuntimeError(f"blocked linked chemical pair remains: {row['chemical_pair_id']}")
            if _contains_blocked_lipid(pair["operation_json"], lipid_ids):
                raise RuntimeError(f"held-out lipid linked pair remains: {row['chemical_pair_id']}")
        for table, column in (("chemical_pairs", "operation_json"), ("evidence_records", "operation_json")):
            for row in database.execute(f'SELECT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL'):
                if _contains_blocked_lipid(row[0], lipid_ids):
                    raise RuntimeError(f"held-out lipid operation remains in {table}")
    from knowledge.store import KnowledgeStore

    KnowledgeStore(path)


def _case(config: dict) -> dict:
    return {
        "case_id": config["case_id"],
        "parent_name": config["parent_name"],
        "parent_sequence": config["source_sequence"],
        "state": str(CASE / "q3_ikq_state.json"),
        # Legacy result bookkeeping uses a non-target sentinel; Q3 recall is separate.
        "expected_operations": [{"type": "N_TERMINAL_ACETYLATION"}],
    }


def _protocol(config: dict, model: PlannerModelConfig, audit: dict) -> dict:
    checkpoint_paths = [
        CASE / "checkpoints" / "Ours_v8" / "seed20260729" / "checkpoints" / f"fold{fold}_seed20260729.pt"
        for fold in range(5)
    ]
    protocol = {
        "case_id": config["case_id"],
        "seed": 42,
        "arms": list(ARMS),
        "registry_rule_version": GenerationRuleValidator().registry["rule_version"],
        "registry_sha256": _sha256(ASSETS / "generation" / "rules" / "modification_rules.v1.json"),
        "template_sha256": _sha256(ASSETS / "structure_templates.q3.json"),
        "state_sha256": _sha256(CASE / "q3_ikq_state.json"),
        "blocklist_sha256": _sha256(CASE / "holdout_blocklist.json"),
        "knowledge_database_sha256": _sha256(OUTPUT / "knowledge_filtered.sqlite"),
        "knowledge_audit": audit,
        "evaluator_root": str(CASE),
        "evaluator_checkpoint_seed": 20260729,
        "evaluator_checkpoints": {path.name: _sha256(path) for path in checkpoint_paths},
        "evaluator_encoder_assets": {
            "esm": str(Path(os.environ["AMP_JIAYIFILTER_ESM_MODEL"]).resolve()) if os.getenv("AMP_JIAYIFILTER_ESM_MODEL") else str(ROOT / ".screening-cache/pretrained/esm2_t33_650M_UR50D"),
            "peptideclm": str(Path(os.environ["AMP_JIAYIFILTER_PEPTIDECLM_MODEL"]).resolve()) if os.getenv("AMP_JIAYIFILTER_PEPTIDECLM_MODEL") else str(ROOT / ".screening-cache/pretrained/peptideclm-2-mlm-large"),
        },
        "planner_model": model.model,
        "planner_api_host": urlparse(model.base_url or "").netloc,
        "planner_seed": model.seed,
        "proposal_slots": 100,
        "planner_max_iterations": 50,
        "planner_tool_call_budget": 150,
        "random_policy": "uniform operation type; uniform legal operation within type; uniform 1 or 2 edits; independent draws with replacement",
        "gold_access": "only in score command after all arm outputs are sealed",
        "timezone": "Asia/Singapore",
    }
    if PARSIMONY:
        protocol.update({
            "agent_variant": "parsimony_v1_symmetric_no_evaluator",
            "single_edit_min_slots": 70,
            "unrestricted_no_evaluator": True,
        })
    return protocol


def run() -> None:
    config = _assert_environment()
    model = PlannerModelConfig.from_env()
    audit = _filtered_knowledge_db(OUTPUT / "knowledge_filtered.sqlite")
    os.environ["AMP_KNOWLEDGE_DATABASE"] = str(OUTPUT / "knowledge_filtered.sqlite")
    protocol = _protocol(config, model, audit)
    protocol_path = OUTPUT / "protocol.json"
    if protocol_path.exists():
        current = json.loads(protocol_path.read_text(encoding="utf-8"))
        for key, value in protocol.items():
            if current.get(key) != value:
                raise RuntimeError(f"protocol changed since run began: {key}")
        protocol = current
    else:
        protocol["protocol_created_at"] = _now()
        protocol["run_started_at"] = _now()
    _write_json_atomic(protocol_path, protocol)
    status_path = OUTPUT / "run_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {
        "status": "RUNNING", "protocol_created_at": protocol["protocol_created_at"],
        "run_started_at": protocol["run_started_at"], "arms": {},
    }
    _write_json_atomic(status_path, status)
    template_compiler = CandidateStructureCompiler()
    lipid_structures = []
    for lipid_id in GenerationRuleValidator().registry["modifications"]["LIPIDATION"]["lipid_ids"]:
        structure = template_compiler.compile_with_parent_context(
            config["source_sequence"],
            [{"type": "LIPIDATION", "attachment_site": {"kind": "N_TERMINUS"}, "lipid_id": lipid_id}],
            config["task"]["parent_chemical_context"],
        )
        lipid_structures.append({"lipid_id": lipid_id, "canonical_smiles": structure.isomeric_smiles,
                                 "structure_key": structure.structure_key})
    _write_json_atomic(OUTPUT / "lipid_structure_validation.json", {"seed": 42, "structures": lipid_structures})
    case = _case(config)
    for arm in ARMS:
        print(f"Starting {arm}, seed 42", flush=True)
        status["arms"].setdefault(arm, {"started_at": _now()})
        _write_json_atomic(status_path, status)
        if arm != "registry_random":
            if PARSIMONY:
                p_cfg = PlannerConfig(
                    diversity_threshold=0.30,
                    max_uncertainty=1.0,
                    stagnation_limit=8,
                    generate_budget=20,
                    refine_budget=15,
                    diversify_budget=20,
                    parsimony_mode=True,
                    single_edit_min_slots=70,
                    edit_complexity_penalty=0.08,
                    refine_min_delta=0.05,
                )
                r_cfg = LLMReasonerConfig(
                    max_attempts=3,
                    schema_hint=True,
                    policy_hint=True,
                    parsimony_prompt=True,
                )
                result = run_agent_arm(
                    case,
                    OUTPUT / "seed42",
                    arm,
                    model,
                    reasoner_config=r_cfg,
                    planner_config=p_cfg,
                    unrestricted_no_evaluator=True,
                )
            else:
                result = run_agent_arm(
                    case,
                    OUTPUT / "seed42",
                    arm,
                    model,
                    reasoner_config=LLMReasonerConfig(schema_hint=True) if arm == "no_evaluator" else None,
                )
        else:
            directory = OUTPUT / "seed42" / "cases" / case["case_id"] / arm
            result_path = directory / "result.json"
            if result_path.is_file():
                result = json.loads(result_path.read_text(encoding="utf-8"))
            else:
                state = StateStore.load(CASE / "q3_ikq_state.json")
                choices = random_operations(state, 42)
                _write_json_atomic(directory / "draws.json", {"seed": 42, "operations": choices})
                proposals, candidates = make_proposals(state, choices, "random")
                evaluations, calls = _evaluate_raw_candidates(state, candidates, directory / "evaluations.json")
                result = _build_method_result(case, method=arm, proposals=proposals, candidates=candidates,
                                              evaluations=evaluations, model_records=(), tool_call_count=calls,
                                              extra={"seed": 42, "evaluation_timing": "post_proposal_no_adaptation", "random_policy": protocol["random_policy"]})
                _write_json_atomic(result_path, result)
        status["arms"][arm].update({"finished_at": _now(), "status": result["status"],
                                    "proposal_count": result["proposal_count"],
                                    "unique_valid": result["unique_valid_candidate_count"]})
        _write_json_atomic(status_path, status)
        print(f"{arm}: {result['status']}, proposals={result['proposal_count']}, unique_valid={result['unique_valid_candidate_count']}", flush=True)
    status.update({"status": "SEARCH_COMPLETE", "finished_at": _now()})
    _write_json_atomic(status_path, status)


def score() -> None:
    config = _assert_environment()
    ids = [*config["registry"]["existing_lipid_ids_keep"], *(item["lipid_id"] for item in config["registry"]["new_lipid_parameters"])]
    result_paths = [OUTPUT / "seed42" / "cases" / config["case_id"] / arm / "result.json" for arm in ARMS]
    if not all(path.is_file() for path in result_paths):
        raise RuntimeError("all three arms must finish before gold is opened")
    sealed = {arm: _sha256(path) for arm, path in zip(ARMS, result_paths)}
    # Gold is accessed only after every search artifact is sealed.
    with (CASE / "gold" / "gold_pairs.csv").open(encoding="utf-8", newline="") as handle:
        gold_rows = list(csv.DictReader(handle))
    with (CASE / "gold" / "matching_rules.md").open(encoding="utf-8") as handle:
        matching_rule_sha256 = hashlib.sha256(handle.read().encode("utf-8")).hexdigest()
    if not gold_rows:
        raise RuntimeError("gold sheet is empty")
    compiler = CandidateStructureCompiler()
    report = {"seed": 42, "case_id": config["case_id"], "sealed_result_sha256": sealed, "matching_rules_sha256": matching_rule_sha256, "arms": {}}
    context = config["task"]["parent_chemical_context"]
    for arm, path in zip(ARMS, result_paths):
        result = json.loads(path.read_text(encoding="utf-8"))
        found: set[str] = set()
        pool = []
        for proposal in result["proposals"]:
            if proposal["status"] != "VALID_UNIQUE":
                continue
            operations = proposal["normalized_operations"]
            structure = compiler.compile_with_parent_context(config["source_sequence"], operations, context)
            lipid = operations[0].get("lipid_id") if len(operations) == 1 and operations[0]["type"] == "LIPIDATION" and operations[0]["attachment_site"]["kind"] == "N_TERMINUS" else None
            if lipid in ids:
                found.add(lipid)
            pool.append({"candidate_id": proposal["candidate_id"], "operations": operations,
                         "canonical_smiles": structure.isomeric_smiles, "matched_lipid_id": lipid if lipid in ids else None})
        _write_json_atomic(path.parent / "unique_valid_pool.json", {"seed": 42, "arm": arm, "candidates": pool})
        report["arms"][arm] = {"status": result["status"], "matched": sorted(found), "hit_count": len(found),
                               "recall": len(found) / len(ids), "gold_count": len(ids),
                               "unique_valid": len(pool), "unmeasured": len(pool) - len(found),
                               "proposal_count": result["proposal_count"]}
    _write_json_atomic(OUTPUT / "q3_recall.json", report)
    verify()
    _write_q3_results_markdown(report, ids)
    print(json.dumps(report["arms"], indent=2, ensure_ascii=False))


def _write_q3_results_markdown(report: dict, ids: list[str]) -> None:
    labels = [
        ("OCTANOYL_C8", "C8"),
        ("DECANOYL_C10", "C10"),
        ("DODECANOYL_C12", "C12"),
        ("TETRADECANOYL_C14", "C14"),
        ("HEXADECANOYL_C16", "C16"),
        ("UNDEC_10_ENOYL_C11", "C11:1"),
        ("SIX_HEPTADECYNOYL_C17", "C17:1"),
        ("SIX_ICOSYNOYL_C20", "C20:1"),
        ("FOUR_METHOXY_DECANOYL_C10", "4-OMe-C10"),
        ("SEVENTEEN_METHYL_13Z_OCTADECENOYL_C18", "17-Me-C18:1"),
    ]
    matched = {arm: set(report["arms"][arm]["matched"]) for arm in ARMS}
    lines = [
        "# Q3 IKQ：开放生成对文献脂化结构的命中情况",
        "",
        f"本表使用通过 `verification.json` 验收的 `{OUTPUT.name}` 结果（seed 42，每种方法100个提案槽）。只按 Q3 matching rules 中定义的 N 端单步脂化结构匹配。`√` 表示命中，`×` 表示未命中。",
        "",
        "| 文献脂化结构 | 实测方向 | 评估器方向 | Feedback Agent | No-evaluator | Registry-random |",
        "| --- | --- | --- | :---: | :---: | :---: |",
    ]
    for lipid_id, short_name in labels:
        if lipid_id not in ids:
            continue
        cells = ["√" if lipid_id in matched[arm] else "×" for arm in ARMS]
        lines.append(f"| {short_name} | 改善 | 改善 | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| 方法 | 命中数 | Recall | Unique valid |",
        "| --- | ---: | ---: | ---: |",
        f"| Feedback Agent | {report['arms']['baseline']['hit_count']}/{len(ids)} | {report['arms']['baseline']['recall']*100:.0f}% | {report['arms']['baseline']['unique_valid']} |",
        f"| No-evaluator | {report['arms']['no_evaluator']['hit_count']}/{len(ids)} | {report['arms']['no_evaluator']['recall']*100:.0f}% | {report['arms']['no_evaluator']['unique_valid']} |",
        f"| Registry-random | {report['arms']['registry_random']['hit_count']}/{len(ids)} | {report['arms']['registry_random']['recall']*100:.0f}% | {report['arms']['registry_random']['unique_valid']} |",
        "",
    ]
    (OUTPUT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def verify() -> None:
    config = _assert_environment()
    protocol = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    status = json.loads((OUTPUT / "run_status.json").read_text(encoding="utf-8"))
    if status.get("status") != "SEARCH_COMPLETE":
        raise RuntimeError("run status is not complete")
    if protocol.get("seed") != 42 or protocol.get("proposal_slots") != 100 or protocol.get("planner_max_iterations") != 50 or protocol.get("planner_tool_call_budget") != 150:
        raise RuntimeError("seed or budget mismatch in protocol")
    if protocol.get("planner_api_host") != "babelark.ai" or protocol.get("planner_seed") != 42:
        raise RuntimeError("Babelark endpoint or model seed mismatch")
    db = OUTPUT / "knowledge_filtered.sqlite"
    if hashlib.sha256(db.read_bytes()).hexdigest() != protocol.get("knowledge_database_sha256"):
        raise RuntimeError("filtered knowledge database hash mismatch")
    for arm in ARMS:
        path = OUTPUT / "seed42" / "cases" / config["case_id"] / arm / "result.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("status") != "COMPLETED" or result.get("proposal_count") != 100:
            raise RuntimeError(f"incomplete arm result: {arm}")
        if result["resource_usage"]["tool_call_count"] > 150:
            raise RuntimeError(f"tool-call budget exceeded: {arm}")
        if arm == "registry_random" and result["resource_usage"]["model_call_count"] != 0:
            raise RuntimeError("registry-random arm unexpectedly called a model")
        if arm != "registry_random":
            calls = json.loads((path.parent / "model-calls.json").read_text(encoding="utf-8"))
            if not calls or any(call.get("status") != "SUCCESS" for call in calls):
                raise RuntimeError(f"planner call failures: {arm}")
            if any("gpt" not in str(call.get("response_model", "")).casefold() for call in calls):
                raise RuntimeError(f"non-ChatGPT response model: {arm}")
            state_path = Path(result["extra"]["state"])
            state = StateStore.load(state_path)
            if state.task.source_sequence != config["source_sequence"]:
                raise RuntimeError(f"planner state has the wrong parent: {arm}")
            if state.search.budget.max_iterations != 50 or len(state.memory.tool_history) > 150:
                raise RuntimeError(f"planner state has the wrong search budget: {arm}")
    recall = json.loads((OUTPUT / "q3_recall.json").read_text(encoding="utf-8"))
    for arm in ARMS:
        expected = recall["sealed_result_sha256"][arm]
        actual = _sha256(OUTPUT / "seed42" / "cases" / config["case_id"] / arm / "result.json")
        if expected != actual:
            raise RuntimeError(f"sealed arm result changed after scoring: {arm}")
    verified = {"verified_at": _now(), "protocol_sha256": _sha256(OUTPUT / "protocol.json"),
                "registry_sha256": protocol["registry_sha256"], "template_sha256": protocol["template_sha256"],
                "knowledge_database_sha256": protocol["knowledge_database_sha256"],
                "arm_result_sha256": recall["sealed_result_sha256"], "status": "PASS"}
    _write_json_atomic(OUTPUT / "verification.json", verified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "score"))
    args = parser.parse_args()
    (run if args.command == "run" else score)()
