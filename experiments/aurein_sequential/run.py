"""Prepare, preflight, and execute the Aurein 1.2 closed-pool sequential experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

from generation.endpoints import api_base_url
from single_agent.model_client import (
    DirectPlannerModelClient,
    PlannerModelConfig,
    PlannerModelError,
)
from experiments.aurein_sequential.dataset import (
    CASE_ID,
    DEFAULT_AUREIN_DIR,
    DEFAULT_JIAYIFILTER_DIR,
    DEFAULT_SEEDS,
    VARIANT_NAMES,
    _word_match,
    prepare_dataset,
    sha256_file,
    write_json_atomic,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "aurein_sequential_seed42_44_20261207"
TOTAL_ROUNDS = 4
PICKS_PER_ROUND = 1
PROMPT_VERSION = "aurein-sequential-v1-2026-12-07"

SYSTEM_PROMPT = (
    "You are an antimicrobial peptide design and candidate-selection planner running a 4-round "
    "sequential discovery campaign (1 candidate selected per round, total budget 4 out of 11 "
    "single-site variants) targeting Enterobacteriaceae with objective antimicrobial_activity: improve. "
    "1) Use the supplied parent sequence analysis, candidate sequences/structures, and (when provided) "
    "prior-round evaluator feedback to form and update an explicit structure-activity hypothesis. "
    "2) Balance potency improvement with avoidance of activity-destroying modifications. "
    "3) When evaluator_feedback is provided, its probabilities (p_improve, p_neutral, p_worsen, "
    "objective_delta = p_improve - p_worsen) come from a frozen holdout structure-activity predictor "
    "rather than wet-lab MIC measurements, so combine predictor feedback with biophysical sequence reasoning. "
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


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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
    pool: Mapping[str, Any],
    order: Sequence[str],
    *,
    round_number: int,
    arm_history: Sequence[Mapping[str, Any]],
    feedback_enabled: bool,
    correction: str | None = None,
) -> str:
    """Build the strictly blind user prompt for a single selection round."""
    by_id = {item["candidate_id"]: item for item in pool["candidates"]}
    selected_set = {entry["selected_candidate_id"] for entry in arm_history}
    remaining_ids = [cid for cid in order if cid not in selected_set]

    prior_rounds = []
    for entry in arm_history:
        feedback_obj = dict(entry["evaluator_feedback"]) if (feedback_enabled and entry.get("evaluator_feedback") is not None) else None
        prior_rounds.append(
            {
                "round": entry["round"],
                "selected_candidate_id": entry["selected_candidate_id"],
                "edit_summary": entry["edit_summary"],
                "modified_sequence": entry["modified_sequence"],
                "previous_active_hypothesis": entry["active_hypothesis"],
                "evaluator_feedback": feedback_obj,
            }
        )

    payload: dict[str, Any] = {
        "case_id": pool["case_id"],
        "target_family": pool["target_family"],
        "objective": pool["objective"],
        "round": round_number,
        "total_rounds": TOTAL_ROUNDS,
        "picks_this_round": PICKS_PER_ROUND,
        "feedback_mode": "frozen_holdout_evaluator" if (feedback_enabled and round_number > 1) else "none",
        "parent": pool["parent"],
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
    jiayifilter_dir: Path = DEFAULT_JIAYIFILTER_DIR,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    base_config: PlannerModelConfig | None = None,
) -> dict[str, Any]:
    """Prepare isolated data, prompt templates, and frozen_config.json."""
    prep_info = prepare_dataset(
        output_root,
        aurein_dir=aurein_dir,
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
            "feedback_mode",
            "parent",
            "prior_rounds",
            "remaining_candidates",
        ],
        "candidate_fields": [
            "candidate_id",
            "modified_sequence",
            "inherited_termini",
            "edit_summary",
            "isomeric_smiles",
            "sequence_descriptors",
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
        "dataset_id": "ampmodify_aurein_sequential_v1",
        "case_id": CASE_ID,
        "prepared_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "requested_model": cfg.model,
        "transport": cfg.transport,
        "endpoint": _sanitized_endpoint(cfg.base_url),
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "max_output_tokens": cfg.max_output_tokens,
        "timeout_seconds": cfg.timeout_seconds,
        "reasoning_effort": cfg.reasoning_effort,
        "schema_strict": cfg.schema_strict,
        "seeds": list(seeds),
        "rounds": TOTAL_ROUNDS,
        "picks_per_round": PICKS_PER_ROUND,
        "candidate_orders": prep_info["orders"],
        "candidate_orders_sha256": hashlib.sha256(
            json.dumps(prep_info["orders"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "prompt_version": PROMPT_VERSION,
        "prompt_file_sha256": sha256_file(prompt_path),
        "planner_pool_sha256": prep_info["pool_sha256"],
        "evaluator_score_sha256": prep_info["evaluator_score_sha256"],
        "blocklist_sha256": prep_info["blocklist_sha256"],
        "evaluator": "Ours-v8 cmp06_v8 Table B binary, Aurein star-holdout, seed 20260729",
        "evaluator_checkpoints_sha256": prep_info["holdout_checkpoints"],
    }
    config_path = output_root / "frozen_config.json"
    write_json_atomic(config_path, frozen_config)
    summary = {
        "output_root": str(output_root),
        "case_id": CASE_ID,
        "candidate_count": prep_info["candidate_count"],
        "seeds": list(seeds),
        "requested_model": cfg.model,
        "endpoint": frozen_config["endpoint"],
        "config_sha256": sha256_file(config_path),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def _verify_frozen_inputs(output_root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config_path = output_root / "frozen_config.json"
    pool_path = output_root / "planner_pool.json"
    prompt_path = output_root / "prompt_templates.json"
    score_path = output_root / "private" / "evaluator_scores.json"
    for req in (config_path, pool_path, prompt_path, score_path):
        if not req.is_file():
            raise FileNotFoundError(f"prepared file missing: {req}; run prepare first")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if sha256_file(pool_path) != config["planner_pool_sha256"]:
        raise ValueError("planner_pool.json changed after freeze")
    if sha256_file(prompt_path) != config["prompt_file_sha256"]:
        raise ValueError("prompt_templates.json changed after freeze")
    if sha256_file(score_path) != config["evaluator_score_sha256"]:
        raise ValueError("private/evaluator_scores.json changed after freeze")

    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    scores = json.loads(score_path.read_text(encoding="utf-8"))["scores"]
    return config, pool, scores


def run_preflight(
    output_root: Path,
    *,
    base_config: PlannerModelConfig | None = None,
    client_factory: Callable[[PlannerModelConfig], Any] | None = None,
) -> dict[str, Any]:
    """Verify API connectivity and JSON schema support prior to formal run."""
    config, _, _ = _verify_frozen_inputs(output_root)
    if (output_root / "model_calls.jsonl").exists() or (output_root / "LOCKED.json").exists():
        raise FileExistsError("experiment has already started; refusing preflight")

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
        schema_name="aurein_sequential_preflight",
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


def run_experiment(
    output_root: Path,
    *,
    base_config: PlannerModelConfig | None = None,
    client_factory: Callable[[PlannerModelConfig], Any] | None = None,
) -> dict[str, Any]:
    """Execute the 3-seed, 4-round shared-R1 sequential experiment and lock logs."""
    config, pool, scores = _verify_frozen_inputs(output_root)
    if (output_root / "LOCKED.json").exists() or (output_root / "model_calls.jsonl").exists():
        raise FileExistsError(f"refusing to append or overwrite existing run in {output_root}")

    cfg_base = _frozen_model_config(base_config)
    if cfg_base.model != config["requested_model"]:
        raise ValueError(f"model mismatch: env={cfg_base.model} vs frozen={config['requested_model']}")

    by_id = {item["candidate_id"]: item for item in pool["candidates"]}
    calls_path = output_root / "model_calls.jsonl"
    full_path = output_root / "full_agent_trajectories.jsonl"
    nofb_path = output_root / "no_evaluator_trajectories.jsonl"
    for path in (calls_path, full_path, nofb_path):
        path.touch(mode=0o600)

    call_count = 0

    def request_decision(
        *,
        seed: int,
        round_number: int,
        arm: str,
        user_prompt: str,
        remaining_ids: list[str],
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        nonlocal call_count
        call_count += 1
        request_index = call_count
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
                    schema_name="aurein_sequential_selection",
                )
                payload = dict(result.payload)
                _append_jsonl(
                    calls_path,
                    {
                        "request_index": request_index,
                        "seed": seed,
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
                    },
                )
                return payload, {
                    "request_index": request_index,
                    "response_model": result.response_model,
                    "response_id": result.response_id,
                    "usage": result.usage,
                }
            except PlannerModelError as exc:
                if exc.transient and attempt < 3:
                    transport_errors.append(str(exc)[:500])
                    time.sleep(2 * attempt)
                    continue
                _append_jsonl(
                    calls_path,
                    {
                        "request_index": request_index,
                        "seed": seed,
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
                    },
                )
                if "structured JSON" in str(exc):
                    return None, {"request_index": request_index, "error": str(exc)[:500]}
                raise

    def step_round(
        *,
        seed: int,
        round_number: int,
        arm: str,
        order: list[str],
        arm_history: list[dict[str, Any]],
        feedback_enabled: bool,
    ) -> dict[str, Any]:
        selected_set = {entry["selected_candidate_id"] for entry in arm_history}
        remaining_ids = [cid for cid in order if cid not in selected_set]
        prompt = build_user_prompt(
            pool,
            order,
            round_number=round_number,
            arm_history=arm_history,
            feedback_enabled=feedback_enabled,
        )
        payload, meta = request_decision(
            seed=seed,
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
                pool,
                order,
                round_number=round_number,
                arm_history=arm_history,
                feedback_enabled=feedback_enabled,
                correction=correction,
            )
            payload, meta = request_decision(
                seed=seed,
                round_number=round_number,
                arm=arm,
                user_prompt=corrected_prompt,
                remaining_ids=remaining_ids,
            )
            decision = _validate_decision(payload, remaining_ids)
        if decision is None:
            raise RuntimeError(
                f"invalid structured decision after retry at seed={seed}, round={round_number}, arm={arm}"
            )
        chosen_id = decision["selected_candidate_id"]
        cand = by_id[chosen_id]
        return {
            "round": round_number,
            "arm": arm,
            "selected_candidate_id": chosen_id,
            "modified_sequence": cand["modified_sequence"],
            "edit_summary": cand["edit_summary"],
            "diagnosis": decision["diagnosis"],
            "active_hypothesis": decision["active_hypothesis"],
            "selection_rationale": decision["selection_rationale"],
            "evaluator_feedback": dict(scores[chosen_id]) if feedback_enabled else None,
            "request_index": meta["request_index"],
            "response_model": meta.get("response_model"),
            "response_id": meta.get("response_id"),
            "retried_format": retried_format,
        }

    for seed in [int(s) for s in config["seeds"]]:
        order = list(config["candidate_orders"][str(seed)])
        r1_full = step_round(
            seed=seed,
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
                    round_number=rnd,
                    arm="no_evaluator",
                    order=order,
                    arm_history=nofb_history,
                    feedback_enabled=False,
                )
            )

        _append_jsonl(
            full_path,
            {
                "case_id": CASE_ID,
                "seed": seed,
                "arm": "full_agent",
                "selected_ids": [step["selected_candidate_id"] for step in full_history],
                "steps": full_history,
            },
        )
        _append_jsonl(
            nofb_path,
            {
                "case_id": CASE_ID,
                "seed": seed,
                "arm": "no_evaluator",
                "selected_ids": [step["selected_candidate_id"] for step in nofb_history],
                "steps": nofb_history,
            },
        )
        print(
            json.dumps(
                {
                    "seed": seed,
                    "round1_shared": r1_full["selected_candidate_id"],
                    "full_agent_ids": [s["selected_candidate_id"] for s in full_history],
                    "no_evaluator_ids": [s["selected_candidate_id"] for s in nofb_history],
                    "requests_so_far": call_count,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    full_rows = _read_jsonl(full_path)
    nofb_rows = _read_jsonl(nofb_path)
    expected_seeds = [int(s) for s in config["seeds"]]
    if [r["seed"] for r in full_rows] != expected_seeds or [r["seed"] for r in nofb_rows] != expected_seeds:
        raise ValueError("trajectory seed mismatch")
    legal_set = set(by_id)
    for f_row, n_row in zip(full_rows, nofb_rows, strict=True):
        if f_row["selected_ids"][0] != n_row["selected_ids"][0]:
            raise ValueError(f"shared round 1 mismatch for seed {f_row['seed']}")
        for row in (f_row, n_row):
            ids = row["selected_ids"]
            if len(ids) != TOTAL_ROUNDS or len(set(ids)) != TOTAL_ROUNDS or not set(ids).issubset(legal_set):
                raise ValueError(f"invalid trajectory IDs for {row['arm']} seed {row['seed']}")

    calls = _read_jsonl(calls_path)
    returned_models = sorted({str(c["response_model"]) for c in calls if c.get("response_model")})
    lock = {
        "status": "LOCKED",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "case_id": CASE_ID,
        "seeds": expected_seeds,
        "rounds": TOTAL_ROUNDS,
        "request_count": call_count,
        "requested_models": [config["requested_model"]],
        "returned_models": returned_models,
        "sha256": {
            "frozen_config.json": sha256_file(output_root / "frozen_config.json"),
            "planner_pool.json": sha256_file(output_root / "planner_pool.json"),
            "prompt_templates.json": sha256_file(output_root / "prompt_templates.json"),
            "private/evaluator_scores.json": sha256_file(output_root / "private/evaluator_scores.json"),
            "model_calls.jsonl": sha256_file(calls_path),
            "full_agent_trajectories.jsonl": sha256_file(full_path),
            "no_evaluator_trajectories.jsonl": sha256_file(nofb_path),
        },
    }
    write_json_atomic(output_root / "LOCKED.json", lock, private=True)
    print(json.dumps({"status": "LOCKED", "request_count": call_count, "returned_models": returned_models}, ensure_ascii=False))
    return lock


def status_summary(output_root: Path) -> dict[str, Any]:
    """Summarize artifact readiness without accessing mic_truth.json."""
    summary = {
        "output_root": str(output_root),
        "prepared": (output_root / "frozen_config.json").is_file(),
        "preflight_passed": (output_root / "preflight.json").is_file(),
        "locked": (output_root / "LOCKED.json").is_file(),
        "analyzed": (output_root / "REPORT.md").is_file() and (output_root / "analysis.json").is_file(),
        "model_call_count": len(_read_jsonl(output_root / "model_calls.jsonl")),
        "full_agent_seeds": [r["seed"] for r in _read_jsonl(output_root / "full_agent_trajectories.jsonl")],
        "no_evaluator_seeds": [r["seed"] for r in _read_jsonl(output_root / "no_evaluator_trajectories.jsonl")],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Aurein 1.2 closed-pool sequential benchmark.")
    parser.add_argument("command", choices=("prepare", "preflight", "run", "analyze", "status", "all"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    output_root = args.output_root.resolve()

    if args.command == "prepare":
        prepare_run(output_root)
    elif args.command == "preflight":
        run_preflight(output_root)
    elif args.command == "run":
        run_experiment(output_root)
    elif args.command == "analyze":
        from experiments.aurein_sequential.analyze import analyze_run

        analyze_run(output_root)
    elif args.command == "status":
        status_summary(output_root)
    elif args.command == "all":
        from experiments.aurein_sequential.analyze import analyze_run

        prepare_run(output_root)
        run_preflight(output_root)
        run_experiment(output_root)
        analyze_run(output_root)


if __name__ == "__main__":
    main()
