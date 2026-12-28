"""Freeze the BUFT inputs and validate chemistry, evidence isolation and scoring."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

from experiments.buft_generation.assets import LIPID_ID, PEG_ID, ROOT
from experiments.extra11.run import DEFAULT_DB, LockedScreeningBackend, digest, make_initial_state, read_json
from generation.endpoints import api_base_url
from generation.validator import GenerationRuleValidator, canonical_json
from knowledge.retrieval import SQLiteEvidenceProvider
from single_agent.exp6_pilot import write_json
from single_agent.model_client import PlannerModelConfig
from single_agent.modification_space import compile_generation_constraints, enumerate_operations
from single_agent.planner import EditStrategy
from single_agent.proposal_benchmark import _candidate_from_operations
from single_agent.state import DesignState
from single_agent.tools.jiayifilter import JiayiFilterConfig, pair_effect_direction
from smiles.compiler import CandidateStructureCompiler

SEEDS = (42, 43, 44)
METHODS = ("feedback", "no_evaluator", "raw_llm", "retrieval_only", "random")
SLOTS = 100
SINGLE_EDIT_SLOTS = 70
MODEL = "gpt-5.6-sol"
DOI = "10.1021/acs.jmedchem.5c01258"
KNOWLEDGE = Path("knowledge/amp_matched_pairs.sqlite")
GOLD = (
    "gold/entities_events.json", "gold/closed_pool.csv", "gold/gold_pairs.csv",
    "gold_scores/seed20260729/cmp06_v8_ensemble.csv",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def configured_model() -> PlannerModelConfig:
    model = PlannerModelConfig.from_env()
    model.validate()
    address = urlparse(api_base_url(model.base_url))
    if (model.model != MODEL or model.transport != "direct" or not model.api_key
            or address.scheme != "https" or address.hostname != "babelark.ai"):
        raise ValueError("BUFT requires a configured direct Babelark gpt-5.6-sol endpoint")
    return model


def make_state(case: Path) -> DesignState:
    source = read_json(case / "search_case.json")
    if source["inherited_operations"] != [{"type": "C_TERMINAL_AMIDATION"}]:
        raise ValueError("BUFT requires inherited C-terminal amidation")
    return make_initial_state({
        "source_sequence": source["source_sequence"],
        "target_family": source["target_family"],
        "parent_amidated": True,
        "parent_acyl": None,
    })


def knowledge_provider(output: Path) -> SQLiteEvidenceProvider:
    return SQLiteEvidenceProvider(output / KNOWLEDGE)


def _holdout_markers(case: Path) -> tuple[list[str], list[str]]:
    block = read_json(case / "holdout_blocklist.json")
    if block["holdout_type"] != "independent_external":
        raise ValueError("Unexpected BUFT holdout type")
    text = [
        DOI, block["case_id"], "BUFT", "Buforin II",
        *block["parent_sequences"],
    ]
    # C8 and C16 are generic catalog terms shared by unrelated experiments.
    tokens = [*map(str, block["peptide_ids"]), *(name for name in block["names"] if name not in {"C8", "C16"})]
    return text, tokens


def filter_knowledge(output: Path, case: Path) -> dict:
    """Block case records and all linked runtime evidence and priors."""
    destination = output / KNOWLEDGE
    destination.parent.mkdir(parents=True, exist_ok=True)
    markers, tokens = _holdout_markers(case)
    token_pattern = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, tokens)) + r")(?![A-Za-z0-9])", re.I)
    folded_markers = [word.casefold() for word in markers]

    def matches(row: sqlite3.Row) -> bool:
        values = " ".join(str(value) for value in row).casefold()
        return any(word in values for word in folded_markers) or bool(token_pattern.search(values))

    with TemporaryDirectory(dir=destination.parent) as temporary:
        database = Path(temporary) / destination.name
        with sqlite3.connect(f"file:{DEFAULT_DB}?mode=ro", uri=True) as source:
            with sqlite3.connect(database) as target:
                source.backup(target)
        with sqlite3.connect(database) as target:
            target.row_factory = sqlite3.Row
            manifest = read_json(DEFAULT_DB.with_name("knowledge_manifest.json"))
            tables = manifest["counts"]["tables"]
            rows = {
                table: target.execute(f'SELECT rowid AS record_rowid,* FROM "{table}"').fetchall()
                for table in tables
            }
            direct = {table: [row for row in records if matches(row)] for table, records in rows.items()}
            sources = {(r["source_collection"], r["source_record_id"]) for r in direct["source_records"]}
            global_pairs = {r["global_pair_id"] for name in ("supplement_pairs", "supplement_metrics")
                            for r in direct[name]}
            pairs = {r["chemical_pair_id"] for records in direct.values() for r in records
                     if "chemical_pair_id" in r.keys() and r["chemical_pair_id"]}
            pairs.update(r["chemical_pair_id"] for r in rows["evidence_records"]
                         if r["chemical_pair_id"] and (r["source_collection"], r["source_record_id"]) in sources)
            pairs.update(r["chemical_pair_id"] for r in rows["supplement_pairs"]
                         if r["chemical_pair_id"] and r["global_pair_id"] in global_pairs)
            records_to_remove = {r["evidence_record_id"] for r in direct["evidence_records"]}
            records_to_remove.update(r["evidence_record_id"] for r in rows["evidence_records"]
                                     if r["chemical_pair_id"] in pairs
                                     or (r["source_collection"], r["source_record_id"]) in sources)

            removed = {}
            for table, records in rows.items():
                direct_ids = {r["record_rowid"] for r in direct[table]}
                rowids = [
                    (r["record_rowid"],) for r in records
                    if r["record_rowid"] in direct_ids
                    or ("chemical_pair_id" in r.keys() and r["chemical_pair_id"] in pairs)
                    or ("global_pair_id" in r.keys() and r["global_pair_id"] in global_pairs)
                    or ("evidence_record_id" in r.keys() and r["evidence_record_id"] in records_to_remove)
                ]
                target.executemany(f'DELETE FROM "{table}" WHERE rowid=?', rowids)
                removed[table] = len(rowids)
                tables[table] = target.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
                if any(matches(r) for r in target.execute(f'SELECT * FROM "{table}"')):
                    raise ValueError(f"BUFT marker remains in {table}")

            runtime = manifest["counts"]["runtime"]
            runtime["evidence_card_count"] = tables["evidence_cards"]
            runtime["pair_effect_count"] = tables["pair_effects"]
            runtime["eligible_observation_count"] = target.execute(
                "SELECT count(*) FROM evidence_records WHERE runtime_eligible=1"
            ).fetchone()[0]
            audit = {
                "source_sha256": digest(DEFAULT_DB),
                "blocklist_sha256": digest(case / "holdout_blocklist.json"),
                "markers": markers, "exact_tokens": tokens, "deleted_rows": removed,
                "blocked_chemical_pairs": len(pairs), "residual_matches": 0,
            }
            manifest["knowledge_version"] += "-buft-filtered"
            manifest["buft_holdout_filter"] = audit
            manifest_hash = hashlib.sha256(canonical_json(manifest).encode("ascii")).hexdigest()
            target.executemany("UPDATE knowledge_metadata SET value=? WHERE key=?", [
                (manifest_hash, "manifest_hash"), (manifest["knowledge_version"], "knowledge_version"),
            ])
        database.replace(destination)
    write_json(destination.with_name("knowledge_manifest.json"), manifest)
    knowledge_provider(output)
    audit["filtered_sha256"] = digest(destination)
    write_json(destination.with_name("filter-audit.json"), audit)
    return audit


def _evaluator_inputs(case: Path) -> dict:
    config = JiayiFilterConfig.from_environment()
    config.validate()
    if config.repository_root.resolve() != case:
        raise ValueError("Use the BUFT case's frozen Ours-v8 checkpoint copies")
    default_path = ROOT / "jiayifilter/checkpoints/Ours_v8/seed20260729/checkpoints"
    weights = {path.name: digest(path) for path in config.checkpoint_paths}
    if any(digest(default_path / name) != value for name, value in weights.items()):
        raise ValueError("BUFT weights must match the original Full ensemble")
    # Hash encoder configuration and weights once when freezing the run.
    encoders = {}
    for name, path in (("esm", config.esm_model_path), ("peptideclm", config.peptideclm_model_path)):
        encoders[name] = {
            "path": str(path.resolve()),
            "files": {item.name: digest(item) for item in sorted(path.iterdir())
                      if item.is_file() and item.suffix in {".json", ".txt", ".bin", ".safetensors"}},
        }
    if config.smiles_batch_size != 1:
        raise ValueError("BUFT requires singleton SMILES encoding to match the archived scorer")
    return {"checkpoint_hashes": weights, "encoders": encoders,
            "online_batch_sizes": [config.esm_batch_size, config.smiles_batch_size]}


def _file_hashes(output: Path) -> dict:
    return {str(path.relative_to(output)): digest(path) for path in sorted(
        [*output.joinpath("assets").rglob("*.json"), *output.joinpath("knowledge").glob("*"),
         output / "initial-state.json"]
    ) if path.is_file()}


def _implementation_hashes() -> dict:
    directories = ("generation", "smiles", "knowledge", "single_agent", "single_agent/tools",
                   "experiments/buft_generation")
    paths = [path for folder in directories for path in (ROOT / folder).glob("*.py")
             if not path.name.startswith("test_")]
    paths.extend(ROOT / name for name in (
        "experiments/extra11/run.py", "experiments/aurein_generation/comparisons.py",
        "single_agent/run_buft_generation.sh",
    ))
    return {str(path.relative_to(ROOT)): digest(path) for path in sorted(paths)}


def verify(output: Path, *, require_model: bool = False) -> dict:
    protocol = read_json(output / "protocol.json")
    audit = read_json(output / "preflight.json", {})
    if audit.get("status") != "PASSED" or audit["protocol_sha256"] != digest(output / "protocol.json"):
        raise ValueError("BUFT requires a passed preflight for the frozen protocol")
    if _file_hashes(output) != protocol["inputs"]:
        raise ValueError("Frozen BUFT inputs changed")
    if require_model:
        model = configured_model()
        if _model_settings(model) != protocol["planner"]:
            raise ValueError("Planner settings changed after protocol freeze")
    return protocol


def _model_settings(model: PlannerModelConfig) -> dict:
    return {
        "model": model.model, "base_url": api_base_url(model.base_url),
        "reasoning_effort": model.reasoning_effort, "schema_strict": model.schema_strict,
        "enable_thinking": model.enable_thinking, "stream": model.stream,
        "temperature": 1.0, "top_p": 1.0, "max_output_tokens": model.max_output_tokens,
    }


def gold_structures(case: Path, state: DesignState) -> tuple[list[dict], list]:
    compiler = CandidateStructureCompiler()
    parent_key = compiler.validate_parent_chemical_context(
        state.task.source_sequence, state.task.parent_chemical_context.to_dict(),
    )[0].structure_key
    entities = {row["name"]: row for row in read_json(case / GOLD[0])}
    if compiler.canonicalize_isomeric_smiles(entities["BUFT"]["smiles"]).structure_key != parent_key:
        raise ValueError("Compiled amidated parent differs from the archive")
    legal = enumerate_operations(compile_generation_constraints(state, EditStrategy()))
    pairs = {row["name"]: row for row in read_csv(case / GOLD[2])}
    rows, candidates = [], []
    cases = read_csv(case / GOLD[1])
    if {row["name"] for row in cases} != {"2C8", "C8", "C16", "PEG5"}:
        raise ValueError("BUFT requires the four archived variants")
    for row in cases:
        name = row["name"]
        operation = json.loads(row["operations_json"])[-1]
        if name == "2C8":
            operation = {"type": "LIPIDATION", "attachment_site": {"kind": "N_TERMINUS"}, "lipid_id": LIPID_ID}
        if name == PEG_ID:
            operation = {"type": "PEGYLATION", "attachment_site": {"kind": "N_TERMINUS"}, "peg_id": PEG_ID}
        candidate = _candidate_from_operations(state, [operation], hypothesis_id="BUFT_PREFLIGHT")
        actual = compiler.compile_with_parent_context(
            state.task.source_sequence, list(candidate.operations), state.task.parent_chemical_context.to_dict(),
        )
        expected = compiler.canonicalize_isomeric_smiles(entities[name]["smiles"])
        if operation not in legal or actual.structure_key != expected.structure_key:
            raise ValueError(f"{name} is not exactly reachable in the active catalog")
        candidates.append(candidate)
        rows.append({
            "variant": name, "pair_id": pairs[name]["pair_id"], "structure_key": expected.structure_key,
            "actual_direction": pairs[name]["actual_direction"], "label_fragile": pairs[name]["label_fragile"],
            "structure_fidelity": row["structure_fidelity"],
        })
    return rows, candidates


def preflight(output: Path, device: str) -> dict:
    model = configured_model()
    case = JiayiFilterConfig.from_environment().repository_root.resolve()
    if (output / "protocol.json").exists() and any(output.glob("*/seed*/run-report.json")):
        protocol = verify(output, require_model=True)
        if _implementation_hashes() != protocol["implementation"] or _evaluator_inputs(case) != protocol["evaluator"]:
            raise ValueError("Implementation or evaluator changed after experiment start")
        return read_json(output / "preflight.json")
    state = make_state(case)
    registry = GenerationRuleValidator().registry["modifications"]
    if len(registry) != 20 or "CANONICAL_RESIDUE_SUBSTITUTION" in registry:
        raise ValueError("BUFT requires the 20-type noncanonical catalog")
    if registry["PEGYLATION"]["peg_ids"] != ["MPEG6_ACETYL", PEG_ID]:
        raise ValueError("Both PEG parameters must be active")
    write_json(output / "initial-state.json", state.to_dict())
    audit = filter_knowledge(output, case)
    evaluator = _evaluator_inputs(case)
    protocol = {
        "experiment": "buft_open_generation_v1", "case_root": str(case),
        "methods": list(METHODS), "seeds": list(SEEDS),
        "budget": {"slots": SLOTS, "iterations": 50, "tool_calls": 150, "max_edits": 2},
        "parsimony_mode": True, "single_edit_min_slots": SINGLE_EDIT_SLOTS,
        "symmetric_no_evaluator": True, "planner": _model_settings(model), "evaluator": evaluator,
        "inputs": _file_hashes(output), "implementation": _implementation_hashes(),
        "gold_hashes": {name: digest(case / name) for name in GOLD},
        "search_inputs": "Parent-only task, isolated 20-type catalog, filtered evidence, and feedback-arm online scores.",
        "registry": {"added_lipid_id": LIPID_ID, "added_peg_id": PEG_ID},
    }
    write_json(output / "protocol.json", protocol)
    gold, candidates = gold_structures(case, state)
    scores = LockedScreeningBackend(output, device).evaluate(state, candidates)
    by_id = {score["candidate_id"]: score for score in scores}
    reference = {row["name"]: row for row in read_csv(case / GOLD[3])}
    directions = ("improve", "neutral", "worsen")
    for row, candidate in zip(gold, candidates, strict=True):
        score = by_id[candidate.id]["secondary_scores"]
        archived = reference[row["variant"]]
        if archived["pair_id"] != row["pair_id"]:
            raise ValueError("Archived probability refers to a different matched pair")
        live = {label: score[f"pair_{label}_probability"] for label in directions}
        expected = {label: float(archived[f"pair_prob_{label}"]) for label in directions}
        row.update(
            online=live, archived=expected, predicted_direction=pair_effect_direction(score),
            archived_direction=archived["pred_direction"],
        )
    margin = lambda probabilities: probabilities["improve"] - probabilities["worsen"]
    online_order = [row["variant"] for row in sorted(gold, key=lambda row: margin(row["online"]), reverse=True)]
    archived_order = [row["variant"] for row in sorted(gold, key=lambda row: margin(row["archived"]), reverse=True)]
    legal = enumerate_operations(compile_generation_constraints(state, EditStrategy()))
    passed = (online_order == archived_order
              and all(row["predicted_direction"] == row["archived_direction"] for row in gold)
              and all(math.isfinite(prob) for row in gold for prob in row["online"].values()))
    result = {
        "status": "PASSED" if passed else "FAILED", "reachable": len(gold), "gold": gold,
        "online_order": online_order, "archived_order": archived_order,
        "max_probability_difference": max(abs(row["online"][label] - row["archived"][label])
                                          for row in gold for label in directions),
        "one_edit_choices": dict(Counter(op["type"] for op in legal)),
        "knowledge_audit": audit,
        "protocol_sha256": digest(output / "protocol.json"),
    }
    write_json(output / "preflight.json", result)
    if not passed:
        raise ValueError("Online five-fold direction or ranking differs from the frozen archive")
    return result
