"""Prepare, preflight, and run the 10-case closed-pool sequential benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

from generation.endpoints import api_base_url
from single_agent.model_client import (
    DirectPlannerModelClient,
    PlannerModelConfig,
    PlannerModelError,
)
from experiments.aurein_sequential.dataset import (
    DEFAULT_AUREIN_DIR,
    DEFAULT_JIAYIFILTER_DIR,
    DEFAULT_SEEDS,
    VARIANT_NAMES,
    _word_match,
    sha256_file,
    write_json_atomic,
)
from experiments.sequential_10cases.dataset import (
    DEFAULT_V2_DIR,
    DEFAULT_V2_RUN_DIR,
    prepare_10case_dataset,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "sequential_10cases_seed42_44_20261207"
TOTAL_ROUNDS = 4
PICKS_PER_ROUND = 1
PROMPT_VERSION = "sequential-10cases-v1-2026-12-07"

SYSTEM_PROMPT = (
    "You are an antimicrobial peptide design and candidate-selection planner running a 4-round "
    "sequential discovery campaign (1 candidate selected per round, total budget 4) targeting the "
    "stated microbial target_family with objective antimicrobial_activity: improve. "
    "The candidate pool may contain canonical residue substitutions or non-canonical chemical "
    "modifications (such as lipidation, branched/aromatic/steroidal acylation, dimerization, "
    "backbone cyclization, sequence reversal, or D-amino-acid stereoisomers). "
    "1) Use the supplied parent sequence/chemical descriptors, each candidate's modification_class, "
    "sequence/chirality/RDKit property shifts (delta_vs_parent), and isomeric_smiles to formulate "
    "and iteratively update an explicit structure-activity hypothesis. "
    "2) Balance potency improvement with avoidance of activity-destroying or overly disruptive edits. "
    "3) When evaluator_feedback is provided (rounds 2-4), its probabilities (p_improve, p_neutral, "
    "p_worsen, objective_delta = p_improve - p_worsen) come from a frozen holdout/out-of-fold "
    "structure-activity predictor rather than wet-lab MIC measurements; probability shifts provide "
    "empirical signal, though fine-grained rankings among close diastereomers or bulky substituents "
    "can carry predictor noise, so integrate predictor feedback critically with medicinal-chemistry "
    "and biophysical principles. "
    "4) Do not rely on external literature memory or guess external identifiers. Return only the requested JSON object."
)


def _sanitized_endpoint(base_url: str | None) -> str | None:
    if not base_url:
        return None
    parsed = urlsplit(base_url)
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("OPENAI_BASE_URL must not contain credentials, query, or fragment")
    normalized = api_base_url(base_url)
    clean = urlsplit(normalized)
    return urlunsplit((clean.scheme, clean.netloc, clean.path.rstrip("/"), "", ""))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp_path.chmod(0o600)
    tmp_path.replace(path)
    path.chmod(0o600)


def response_schema(remaining_ids: Sequence[str]) -> dict[str, Any]:
    """Return the JSON schema for selecting one candidate plus explicit hypothesis fields."""
    return {
        "type": "object",
        "properties": {
            "diagnosis": {"type": "string"},
            "active_hypothesis": {"type": "string"},
            "selected_candidate_id": {"type": "string", "enum": list(remaining_ids)},
            "selection_rationale": {"type": "string"},
        },
        "required": ["diagnosis", "active_hypothesis", "selected_candidate_id", "selection_rationale"],
        "additionalProperties": False,
    }


def _validate_decision(payload: Any, remaining_ids: Sequence[str]) -> dict[str, str] | None:
    if not isinstance(payload, Mapping):
        return None
    required = ("diagnosis", "active_hypothesis", "selected_candidate_id", "selection_rationale")
    if set(payload.keys()) != set(required):
        return None
    cleaned: dict[str, str] = {}
    for key in required:
        val = payload.get(key)
        if not isinstance(val, str) or not val.strip():
            return None
        cleaned[key] = val.strip()
    if cleaned["selected_candidate_id"] not in set(remaining_ids):
        return None
    return cleaned


def _audit_prompt(
    prompt_text: str,
    *,
    feedback_enabled: bool,
    round_number: int,
    selected_prior_ids: Sequence[str],
    remaining_ids: Sequence[str],
) -> None:
    parsed = json.loads(prompt_text)
    harness_payload = {
        **parsed,
        "prior_rounds": [
            {k: v for k, v in entry.items() if k != "previous_active_hypothesis"}
            for entry in parsed["prior_rounds"]
        ],
    }
    harness_text = json.dumps(harness_payload, ensure_ascii=False)
    lower = harness_text.casefold()
    for forbidden in (
        "mic_truth",
        "parent_mic",
        "modified_mic",
        "actual_direction",
        "delta_log2",
        "aurein",
        "migon",
        "migoń",
        "kr-12",
        "kr12",
        "pep05",
        "gunasekera",
    ):
        if forbidden in lower:
            raise AssertionError(f"forbidden truth/leakage term in user prompt: {forbidden}")
    for variant in VARIANT_NAMES:
        if _word_match(harness_text, variant):
            raise AssertionError(f"raw variant name leaked into user prompt: {variant}")

    if not feedback_enabled or round_number == 1:
        for score_key in ("p_improve", "p_worsen", "objective_delta"):
            if score_key in lower:
                raise AssertionError(f"evaluator feedback leaked into {score_key} when disabled")
    else:
        prior_ids = [entry["selected_candidate_id"] for entry in parsed["prior_rounds"]]
        if prior_ids != list(selected_prior_ids):
            raise AssertionError("prior_rounds IDs mismatch")
        if set(prior_ids) & set(remaining_ids):
            raise AssertionError("selected candidate reappeared in remaining_candidates")
        for cand in parsed["remaining_candidates"]:
            if any(k in cand for k in ("p_improve", "p_neutral", "p_worsen", "objective_delta", "predicted_direction")):
                raise AssertionError("unselected candidate contains evaluator scores")


def build_user_prompt(
    case: Mapping[str, Any],
    order: Sequence[str],
    *,
    round_number: int,
    arm_history: Sequence[Mapping[str, Any]],
    feedback_enabled: bool,
    correction: str | None = None,
) -> str:
    """Build the strictly blind user prompt for a single case and selection round."""
    by_id = {item["candidate_id"]: item for item in case["candidates"]}
    selected_set = {entry["selected_candidate_id"] for entry in arm_history}
    remaining_ids = [cid for cid in order if cid not in selected_set]

    prior_rounds = []
    for entry in arm_history:
        feedback_obj = (
            dict(entry["evaluator_feedback"])
            if (feedback_enabled and entry.get("evaluator_feedback") is not None)
            else None
        )
        prior_entry: dict[str, Any] = {
            "round": entry["round"],
            "selected_candidate_id": entry["selected_candidate_id"],
            "modification_class": entry["modification_class"],
            "previous_active_hypothesis": entry["active_hypothesis"],
            "evaluator_feedback": feedback_obj,
        }
        if entry.get("edit_summary") is not None:
            prior_entry["edit_summary"] = entry["edit_summary"]
        if entry.get("modified_sequence") is not None:
            prior_entry["modified_sequence"] = entry["modified_sequence"]
        prior_rounds.append(prior_entry)

    payload: dict[str, Any] = {
        "case_id": case["case_id"],
        "target_family": case["target_family"],
        "objective": case["objective"],
        "round": round_number,
        "total_rounds": TOTAL_ROUNDS,
        "picks_this_round": PICKS_PER_ROUND,
        "pool_size": len(case["candidates"]),
        "feedback_mode": "frozen_holdout_evaluator" if (feedback_enabled and round_number > 1) else "none",
        "parent": case["parent"],
        "prior_rounds": prior_rounds,
        "remaining_candidates": [by_id[cid] for cid in remaining_ids],
    }
    if correction:
        payload["format_correction"] = correction

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    _audit_prompt(
        text,
        feedback_enabled=feedback_enabled,
        round_number=round_number,
        selected_prior_ids=[entry["selected_candidate_id"] for entry in arm_history],
        remaining_ids=remaining_ids,
    )
    return text


def _frozen_model_config(base_config: PlannerModelConfig | None = None) -> PlannerModelConfig:
    cfg = base_config or PlannerModelConfig.from_env()
    normalized_url = _sanitized_endpoint(cfg.base_url)
    cfg = replace(
        cfg,
        base_url=normalized_url,
        transport="direct",
        temperature=1.0,
        top_p=1.0,
        max_output_tokens=4096,
        schema_strict=False,
    )
    cfg.validate()
    return cfg


def prepare_run(
    output_root: Path,
    *,
    aurein_dir: Path = DEFAULT_AUREIN_DIR,
    v2_dir: Path = DEFAULT_V2_DIR,
    v2_run_dir: Path = DEFAULT_V2_RUN_DIR,
    jiayifilter_dir: Path = DEFAULT_JIAYIFILTER_DIR,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    base_config: PlannerModelConfig | None = None,
) -> dict[str, Any]:
    """Prepare isolated 10-case pools, prompt templates, and frozen_config.json."""
    prep_info = prepare_10case_dataset(
        output_root,
        aurein_dir=aurein_dir,
        v2_dir=v2_dir,
        v2_run_dir=v2_run_dir,
        jiayifilter_dir=jiayifilter_dir,
        seeds=seeds,
    )
    cfg = _frozen_model_config(base_config)
    prompt_payload = {
        "prompt_version": PROMPT_VERSION,
        "system_prompt": SYSTEM_PROMPT,
        "user_payload_fields": [
            "case_id",
            "target_family",
            "objective",
            "round",
            "total_rounds",
            "picks_this_round",
            "pool_size",
            "feedback_mode",
            "parent",
            "prior_rounds",
            "remaining_candidates",
        ],
        "candidate_fields": [
            "candidate_id",
            "modification_class",
            "sequence_anchor",
            "isomeric_smiles",
            "rdkit_descriptors",
            "delta_vs_parent",
            "optional:modified_sequence,inherited_termini,edit_summary,sequence_descriptors",
        ],
        "response_fields": [
            "diagnosis",
            "active_hypothesis",
            "selected_candidate_id",
            "selection_rationale",
        ],
    }
    prompt_path = output_root / "prompt_templates.json"
    write_json_atomic(prompt_path, prompt_payload)

    frozen_config = {
        "benchmark_id": "ampmodify_sequential_10cases_v1",
        "prepared_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "case_count": prep_info["case_count"],
        "total_candidates": prep_info["total_candidates"],
        "requested_model": cfg.model,
        "transport": cfg.transport,
        "endpoint": _sanitized_endpoint(cfg.base_url),
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "max_output_tokens": cfg.max_output_tokens,
        "timeout_seconds": cfg.timeout_seconds,
        "reasoning_effort": cfg.reasoning_effort,
        "schema_strict": cfg.schema_strict,
        "seeds": [int(s) for s in seeds],
        "rounds": TOTAL_ROUNDS,
        "picks_per_round": PICKS_PER_ROUND,
        "candidate_orders": prep_info["orders"],
        "candidate_orders_sha256": hashlib.sha256(
            json.dumps(prep_info["orders"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "prompt_version": PROMPT_VERSION,
        "prompt_file_sha256": sha256_file(prompt_path),
        "planner_pools_sha256": prep_info["pools_sha256"],
        "evaluator_score_sha256": prep_info["evaluator_score_sha256"],
        "blocklist_sha256": prep_info["blocklist_sha256"],
        "evaluator": "Ours-v8 cmp06_v8 Table B binary seed 20260729 (Aurein star-holdout 5-fold + v2 routed single outer-test fold)",
        "evaluator_checkpoints_sha256": prep_info["checkpoints_sha256"],
    }
    config_path = output_root / "frozen_config.json"
    write_json_atomic(config_path, frozen_config)
    summary = {
        "output_root": str(output_root),
        "case_count": prep_info["case_count"],
        "total_candidates": prep_info["total_candidates"],
        "seeds": [int(s) for s in seeds],
        "requested_model": cfg.model,
        "endpoint": frozen_config["endpoint"],
        "config_sha256": sha256_file(config_path),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def _verify_frozen_inputs(output_root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config_path = output_root / "frozen_config.json"
    pools_path = output_root / "planner_pools.json"
    prompt_path = output_root / "prompt_templates.json"
    score_path = output_root / "private" / "evaluator_scores.json"
    for req in (config_path, pools_path, prompt_path, score_path):
        if not req.is_file():
            raise FileNotFoundError(f"prepared file missing: {req}; run prepare first")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if sha256_file(pools_path) != config["planner_pools_sha256"]:
        raise ValueError("planner_pools.json changed after freeze")
    if sha256_file(prompt_path) != config["prompt_file_sha256"]:
        raise ValueError("prompt_templates.json changed after freeze")
    if sha256_file(score_path) != config["evaluator_score_sha256"]:
        raise ValueError("private/evaluator_scores.json changed after freeze")

    pools = json.loads(pools_path.read_text(encoding="utf-8"))
    scores = json.loads(score_path.read_text(encoding="utf-8"))["scores"]
    return config, pools, scores


def run_preflight(
    output_root: Path,
    *,
    base_config: PlannerModelConfig | None = None,
    client_factory: Callable[[PlannerModelConfig], Any] | None = None,
) -> dict[str, Any]:
    """Verify API connectivity and JSON schema support prior to formal run."""
    config, _, _ = _verify_frozen_inputs(output_root)
    if (output_root / "LOCKED.json").exists():
        raise FileExistsError("experiment is already LOCKED; refusing preflight")

    cfg = _frozen_model_config(base_config)
    if cfg.model != config["requested_model"]:
        raise ValueError(f"model mismatch: env={cfg.model} vs frozen={config['requested_model']}")
    first_seed = int(config["seeds"][0])
    cfg = replace(cfg, seed=first_seed)
    client = client_factory(cfg) if client_factory is not None else DirectPlannerModelClient(cfg)
    result = client.complete_json(
        system_prompt="Return the requested JSON object. This connectivity check is not part of the experiment.",
        user_prompt='{"connectivity_test": true}',
        schema={
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        },
        schema_name="sequential_10cases_preflight",
    )
    if result.payload.get("ok") is not True:
        raise RuntimeError(f"preflight returned unexpected payload: {result.payload}")

    preflight_record = {
        "status": "passed",
        "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "requested_model": cfg.model,
        "response_model": result.response_model,
        "response_id": result.response_id,
        "usage": result.usage,
        "seed": cfg.seed,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "max_output_tokens": cfg.max_output_tokens,
        "note": "synthetic connectivity check; excluded from experiment analyses",
    }
    write_json_atomic(output_root / "preflight.json", preflight_record)
    print(json.dumps(preflight_record, ensure_ascii=False))
    return preflight_record


def _valid_checkpoint(
    ckpt: Mapping[str, Any],
    *,
    seed: int,
    case: Mapping[str, Any],
) -> bool:
    case_id = str(case["case_id"])
    legal_ids = {c["candidate_id"] for c in case["candidates"]}
    if ckpt.get("seed") != seed or ckpt.get("case_id") != case_id:
        return False
    full = ckpt.get("full_agent")
    nofb = ckpt.get("no_evaluator")
    if not isinstance(full, Mapping) or not isinstance(nofb, Mapping):
        return False
    f_ids = full.get("selected_ids")
    n_ids = nofb.get("selected_ids")
    if not isinstance(f_ids, list) or not isinstance(n_ids, list):
        return False
    if len(f_ids) != TOTAL_ROUNDS or len(n_ids) != TOTAL_ROUNDS:
        return False
    if len(set(f_ids)) != TOTAL_ROUNDS or len(set(n_ids)) != TOTAL_ROUNDS:
        return False
    if not set(f_ids).issubset(legal_ids) or not set(n_ids).issubset(legal_ids):
        return False
    return f_ids[0] == n_ids[0]


def run_experiment(
    output_root: Path,
    *,
    parallel: int = 5,
    base_config: PlannerModelConfig | None = None,
    client_factory: Callable[[PlannerModelConfig], Any] | None = None,
) -> dict[str, Any]:
    """Execute the 10-case × 3-seed sequential experiment with atomic per-case checkpoints."""
    if parallel < 1:
        raise ValueError("parallel must be >= 1")
    config, pools, scores = _verify_frozen_inputs(output_root)
    if (output_root / "LOCKED.json").exists():
        raise FileExistsError(f"refusing to modify already locked run in {output_root}")

    cfg_base = _frozen_model_config(base_config)
    if cfg_base.model != config["requested_model"]:
        raise ValueError(f"model mismatch: env={cfg_base.model} vs frozen={config['requested_model']}")

    cases = list(pools["cases"])
    calls_path = output_root / "model_calls.jsonl"
    if not calls_path.exists():
        calls_path.touch(mode=0o600)
    ckpt_dir = output_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    existing_calls = _read_jsonl(calls_path)
    call_counter = max((int(row.get("request_index", 0)) for row in existing_calls), default=0)
    log_lock = threading.Lock()

    def log_call(record_base: Mapping[str, Any]) -> int:
        nonlocal call_counter
        with log_lock:
            call_counter += 1
            idx = call_counter
            row = {"request_index": idx, **record_base}
            with calls_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            return idx

    def request_decision(
        *,
        seed: int,
        case_id: str,
        round_number: int,
        arm: str,
        user_prompt: str,
        remaining_ids: list[str],
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        seed_cfg = replace(cfg_base, seed=seed)
        attempt = 0
        transport_errors: list[str] = []
        while True:
            attempt += 1
            client = client_factory(seed_cfg) if client_factory is not None else DirectPlannerModelClient(seed_cfg)
            try:
                result = client.complete_json(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    schema=response_schema(remaining_ids),
                    schema_name="sequential_10cases_selection",
                )
                payload = dict(result.payload)
                req_idx = log_call(
                    {
                        "seed": seed,
                        "case_id": case_id,
                        "round": round_number,
                        "arm": arm,
                        "attempt": attempt,
                        "requested_model": seed_cfg.model,
                        "response_model": result.response_model,
                        "response_id": result.response_id,
                        "usage": result.usage,
                        "temperature": seed_cfg.temperature,
                        "top_p": seed_cfg.top_p,
                        "max_output_tokens": seed_cfg.max_output_tokens,
                        "system_prompt": SYSTEM_PROMPT,
                        "user_prompt": user_prompt,
                        "remaining_candidate_ids": remaining_ids,
                        "response_payload": payload,
                        "transport_errors": transport_errors,
                        "status": "response_received",
                    }
                )
                return payload, {
                    "request_index": req_idx,
                    "response_model": result.response_model,
                    "response_id": result.response_id,
                    "usage": result.usage,
                }
            except PlannerModelError as exc:
                if exc.transient and attempt < 4:
                    transport_errors.append(str(exc)[:500])
                    time.sleep(2 * attempt)
                    continue
                req_idx = log_call(
                    {
                        "seed": seed,
                        "case_id": case_id,
                        "round": round_number,
                        "arm": arm,
                        "attempt": attempt,
                        "requested_model": seed_cfg.model,
                        "system_prompt": SYSTEM_PROMPT,
                        "user_prompt": user_prompt,
                        "remaining_candidate_ids": remaining_ids,
                        "transport_errors": transport_errors,
                        "error": str(exc)[:1000],
                        "status": "response_format_error" if "structured JSON" in str(exc) else "transport_error",
                    }
                )
                if "structured JSON" in str(exc):
                    return None, {"request_index": req_idx, "error": str(exc)[:500]}
                raise

    def step_round(
        *,
        seed: int,
        case: Mapping[str, Any],
        round_number: int,
        arm: str,
        order: list[str],
        arm_history: list[dict[str, Any]],
        feedback_enabled: bool,
    ) -> dict[str, Any]:
        case_id = str(case["case_id"])
        by_id = {item["candidate_id"]: item for item in case["candidates"]}
        selected_set = {entry["selected_candidate_id"] for entry in arm_history}
        remaining_ids = [cid for cid in order if cid not in selected_set]
        prompt = build_user_prompt(
            case,
            order,
            round_number=round_number,
            arm_history=arm_history,
            feedback_enabled=feedback_enabled,
        )
        payload, meta = request_decision(
            seed=seed,
            case_id=case_id,
            round_number=round_number,
            arm=arm,
            user_prompt=prompt,
            remaining_ids=remaining_ids,
        )
        decision = _validate_decision(payload, remaining_ids)
        retried_format = False
        if decision is None:
            retried_format = True
            correction = (
                "Your previous response was invalid or empty. Return a single JSON object with "
                "non-empty strings for diagnosis, active_hypothesis, selection_rationale, and "
                "selected_candidate_id chosen strictly from remaining_candidates."
            )
            corrected_prompt = build_user_prompt(
                case,
                order,
                round_number=round_number,
                arm_history=arm_history,
                feedback_enabled=feedback_enabled,
                correction=correction,
            )
            payload, meta = request_decision(
                seed=seed,
                case_id=case_id,
                round_number=round_number,
                arm=arm,
                user_prompt=corrected_prompt,
                remaining_ids=remaining_ids,
            )
            decision = _validate_decision(payload, remaining_ids)
        if decision is None:
            raise RuntimeError(
                f"invalid structured decision after retry at seed={seed}, case={case_id}, round={round_number}, arm={arm}"
            )
        chosen_id = decision["selected_candidate_id"]
        cand = by_id[chosen_id]
        score_obj = dict(scores[f"{case_id}::{chosen_id}"])
        step_obj: dict[str, Any] = {
            "round": round_number,
            "arm": arm,
            "selected_candidate_id": chosen_id,
            "modification_class": cand["modification_class"],
            "diagnosis": decision["diagnosis"],
            "active_hypothesis": decision["active_hypothesis"],
            "selection_rationale": decision["selection_rationale"],
            "evaluator_feedback": score_obj if feedback_enabled else None,
            "request_index": meta["request_index"],
            "response_model": meta.get("response_model"),
            "response_id": meta.get("response_id"),
            "retried_format": retried_format,
        }
        if "edit_summary" in cand:
            step_obj["edit_summary"] = cand["edit_summary"]
        if "modified_sequence" in cand:
            step_obj["modified_sequence"] = cand["modified_sequence"]
        return step_obj

    def run_seed_case(seed: int, case: Mapping[str, Any]) -> dict[str, Any]:
        case_id = str(case["case_id"])
        ckpt_path = ckpt_dir / f"seed{seed}_{case_id}.json"
        if ckpt_path.is_file():
            loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if _valid_checkpoint(loaded, seed=seed, case=case):
                return loaded

        order = list(config["candidate_orders"][f"{seed}:{case_id}"])
        r1_full = step_round(
            seed=seed,
            case=case,
            round_number=1,
            arm="shared_round1",
            order=order,
            arm_history=[],
            feedback_enabled=True,
        )
        r1_nofb = {**r1_full, "evaluator_feedback": None}

        full_history = [r1_full]
        nofb_history = [r1_nofb]
        for rnd in range(2, TOTAL_ROUNDS + 1):
            full_history.append(
                step_round(
                    seed=seed,
                    case=case,
                    round_number=rnd,
                    arm="full_agent",
                    order=order,
                    arm_history=full_history,
                    feedback_enabled=True,
                )
            )
            nofb_history.append(
                step_round(
                    seed=seed,
                    case=case,
                    round_number=rnd,
                    arm="no_evaluator",
                    order=order,
                    arm_history=nofb_history,
                    feedback_enabled=False,
                )
            )

        record = {
            "case_id": case_id,
            "parent_id": case["parent_id"],
            "parent_family_id": case["parent_family_id"],
            "seed": seed,
            "full_agent": {
                "case_id": case_id,
                "parent_id": case["parent_id"],
                "parent_family_id": case["parent_family_id"],
                "seed": seed,
                "arm": "full_agent",
                "selected_ids": [step["selected_candidate_id"] for step in full_history],
                "steps": full_history,
            },
            "no_evaluator": {
                "case_id": case_id,
                "parent_id": case["parent_id"],
                "parent_family_id": case["parent_family_id"],
                "seed": seed,
                "arm": "no_evaluator",
                "selected_ids": [step["selected_candidate_id"] for step in nofb_history],
                "steps": nofb_history,
            },
        }
        write_json_atomic(ckpt_path, record, private=True)
        return record

    all_records: dict[tuple[int, str], dict[str, Any]] = {}
    for seed in [int(s) for s in config["seeds"]]:
        with ThreadPoolExecutor(max_workers=parallel) as pool_exec:
            futures = {pool_exec.submit(run_seed_case, seed, case): str(case["case_id"]) for case in cases}
            for fut in as_completed(futures):
                case_id = futures[fut]
                rec = fut.result()
                all_records[(seed, case_id)] = rec
                print(
                    json.dumps(
                        {
                            "seed": seed,
                            "case_id": case_id,
                            "round1_shared": rec["full_agent"]["selected_ids"][0],
                            "full_agent_ids": rec["full_agent"]["selected_ids"],
                            "no_evaluator_ids": rec["no_evaluator"]["selected_ids"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    ordered_keys = sorted(all_records.keys(), key=lambda item: (item[0], item[1]))
    full_rows = [all_records[key]["full_agent"] for key in ordered_keys]
    nofb_rows = [all_records[key]["no_evaluator"] for key in ordered_keys]
    expected_count = len(config["seeds"]) * len(cases)
    if len(full_rows) != expected_count or len(nofb_rows) != expected_count:
        raise ValueError(f"expected {expected_count} trajectory pairs, got {len(full_rows)}")

    cases_by_id = {str(c["case_id"]): c for c in cases}
    for f_row, n_row in zip(full_rows, nofb_rows, strict=True):
        cid = str(f_row["case_id"])
        legal = {item["candidate_id"] for item in cases_by_id[cid]["candidates"]}
        if f_row["selected_ids"][0] != n_row["selected_ids"][0]:
            raise ValueError(f"shared round-1 mismatch for {cid} seed {f_row['seed']}")
        for row in (f_row, n_row):
            ids = row["selected_ids"]
            if len(ids) != TOTAL_ROUNDS or len(set(ids)) != TOTAL_ROUNDS or not set(ids).issubset(legal):
                raise ValueError(f"invalid trajectory IDs for {row['arm']} {cid} seed {row['seed']}")

    full_path = output_root / "full_agent_trajectories.jsonl"
    nofb_path = output_root / "no_evaluator_trajectories.jsonl"
    _write_jsonl_atomic(full_path, full_rows)
    _write_jsonl_atomic(nofb_path, nofb_rows)

    calls = _read_jsonl(calls_path)
    returned_models = sorted({str(c["response_model"]) for c in calls if c.get("response_model")})
    format_errors = sum(1 for c in calls if c.get("status") == "response_format_error")
    lock = {
        "status": "LOCKED",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark_id": config["benchmark_id"],
        "case_count": len(cases),
        "seeds": [int(s) for s in config["seeds"]],
        "rounds": TOTAL_ROUNDS,
        "trajectory_pairs": len(full_rows),
        "request_count": len(calls),
        "response_format_errors": format_errors,
        "requested_models": [config["requested_model"]],
        "returned_models": returned_models,
        "sha256": {
            "frozen_config.json": sha256_file(output_root / "frozen_config.json"),
            "planner_pools.json": sha256_file(output_root / "planner_pools.json"),
            "prompt_templates.json": sha256_file(output_root / "prompt_templates.json"),
            "private/evaluator_scores.json": sha256_file(output_root / "private/evaluator_scores.json"),
            "model_calls.jsonl": sha256_file(calls_path),
            "full_agent_trajectories.jsonl": sha256_file(full_path),
            "no_evaluator_trajectories.jsonl": sha256_file(nofb_path),
        },
    }
    write_json_atomic(output_root / "LOCKED.json", lock, private=True)
    print(
        json.dumps(
            {
                "status": "LOCKED",
                "trajectory_pairs": len(full_rows),
                "request_count": len(calls),
                "response_format_errors": format_errors,
                "returned_models": returned_models,
            },
            ensure_ascii=False,
        )
    )
    return lock


def status_summary(output_root: Path) -> dict[str, Any]:
    """Summarize artifact readiness without accessing mic_truth.json."""
    ckpt_dir = output_root / "checkpoints"
    ckpts = sorted(p.name for p in ckpt_dir.glob("seed*.json")) if ckpt_dir.is_dir() else []
    summary = {
        "output_root": str(output_root),
        "prepared": (output_root / "frozen_config.json").is_file(),
        "preflight_passed": (output_root / "preflight.json").is_file(),
        "checkpoint_count": len(ckpts),
        "locked": (output_root / "LOCKED.json").is_file(),
        "analyzed": (output_root / "REPORT.md").is_file() and (output_root / "analysis.json").is_file(),
        "model_call_count": len(_read_jsonl(output_root / "model_calls.jsonl")),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10-case combined closed-pool sequential benchmark.")
    parser.add_argument("command", choices=("prepare", "preflight", "run", "analyze", "status", "all"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--parallel", type=int, default=5)
    args = parser.parse_args()
    output_root = args.output_root.resolve()

    if args.command == "prepare":
        prepare_run(output_root)
    elif args.command == "preflight":
        run_preflight(output_root)
    elif args.command == "run":
        run_experiment(output_root, parallel=args.parallel)
    elif args.command == "analyze":
        from experiments.sequential_10cases.analyze import analyze_10case_run

        analyze_10case_run(output_root)
    elif args.command == "status":
        status_summary(output_root)
    elif args.command == "all":
        from experiments.sequential_10cases.analyze import analyze_10case_run

        prepare_run(output_root)
        run_preflight(output_root)
        run_experiment(output_root, parallel=args.parallel)
        analyze_10case_run(output_root)


if __name__ == "__main__":
    main()
