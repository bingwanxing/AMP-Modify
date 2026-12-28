#!/usr/bin/env python3
"""Prepare and execute the v2 blind-feedback selection experiment."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

_CLIENT_SPEC = importlib.util.spec_from_file_location(
    "_ampmodify_planner_model_client", ROOT / "single_agent/model_client.py"
)
if _CLIENT_SPEC is None or _CLIENT_SPEC.loader is None:
    raise ImportError("cannot load the existing planner model client")
_CLIENT_MODULE = importlib.util.module_from_spec(_CLIENT_SPEC)
sys.modules[_CLIENT_SPEC.name] = _CLIENT_MODULE
_CLIENT_SPEC.loader.exec_module(_CLIENT_MODULE)
DirectPlannerModelClient = _CLIENT_MODULE.DirectPlannerModelClient
PlannerModelConfig = _CLIENT_MODULE.PlannerModelConfig
PlannerModelError = _CLIENT_MODULE.PlannerModelError

REPEATS = (1729, 2718, 3141)
SCORE_COLUMNS = ("pair_prob_improve", "pair_prob_neutral", "pair_prob_worsen")
PROMPT_VERSION = "blind-feedback-v2-structure-only-2026-11-12"
SYSTEM_PROMPT = (
    "You are an antimicrobial peptide candidate-selection planner. Choose exactly two "
    "distinct candidate IDs from the supplied remaining candidates for the stated target "
    "family. Use only the structures and information in this request. Do not use or seek "
    "external information. Return only the requested JSON object."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any, *, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if private:
        path.chmod(0o600)


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def run_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = BENCH / "runs" / path
    path = path.resolve()
    if not path.is_relative_to((BENCH / "runs").resolve()):
        raise ValueError("run directory must be inside blind_feedback_benchmark_v2/runs")
    return path


def _unique_entity(smiles: str, by_smiles: dict[str, list[dict[str, Any]]], label: str) -> dict[str, Any]:
    matches = by_smiles.get(smiles, [])
    if len(matches) != 1:
        raise ValueError(f"{label}: expected one exact isomeric-SMILES match, found {len(matches)}")
    return matches[0]


def _sanitized_endpoint(base_url: str | None) -> str | None:
    if not base_url:
        return None
    parsed = urlsplit(base_url)
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("OPENAI_BASE_URL must not contain credentials, query, or fragment")
    path = parsed.path.rstrip("/")
    if path.endswith("/responses"):
        path = path[: -len("/responses")]
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _normalized_base_url(base_url: str | None) -> str | None:
    endpoint = _sanitized_endpoint(base_url)
    return endpoint


def prepare(run_dir: Path) -> None:
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run directory: {run_dir}")
    run_dir.mkdir(mode=0o700, parents=True)
    (run_dir / "private").mkdir(mode=0o700)

    cases = json.loads((BENCH / "planner" / "cases.json").read_text(encoding="utf-8"))["cases"]
    route_data = json.loads((BENCH / "evaluator" / "fold_routes.json").read_text(encoding="utf-8"))
    routes = {item["case_id"]: item for item in route_data["case_routes"]}
    entities_path = ROOT / "jiayifilter/model_ready/repaired_v10/entity_modeling_table.parquet"
    entity_table = pd.read_parquet(
        entities_path,
        columns=["peptide_id", "chemical_entity_key", "representative_isomeric_smiles", "parent_family_key"],
    )
    by_smiles: dict[str, list[dict[str, Any]]] = {}
    for row in entity_table.dropna(subset=["representative_isomeric_smiles"]).to_dict("records"):
        by_smiles.setdefault(str(row["representative_isomeric_smiles"]), []).append(row)

    prediction_path = ROOT / (
        "jiayifilter/reports/connected_cv_v10_binary/cmp06_v8/seed20260729/"
        "oof_pair_predictions.parquet"
    )
    prediction_columns = [
        "pair_id", "split", "target_family_head", "source_peptide_id", "target_peptide_id",
        "cv_fold", *SCORE_COLUMNS,
    ]
    predictions = pd.read_parquet(prediction_path, columns=prediction_columns)
    scored: dict[str, dict[str, Any]] = {}
    max_duplicate_spread = 0.0
    source_row_count = 0
    family_map: dict[str, str] = {}

    for case in cases:
        case_id = case["case_id"]
        route = routes[case_id]
        fold = int(route["outer_test_fold"])
        checkpoint = (BENCH / route["checkpoint"]).resolve()
        if not checkpoint.is_file() or sha256(checkpoint) != route["checkpoint_sha256"]:
            raise ValueError(f"{case_id}: routed checkpoint missing or SHA-256 mismatch")
        parent = _unique_entity(case["parent"]["isomeric_smiles"], by_smiles, f"{case_id} parent")
        parent_id = int(parent["peptide_id"])
        family_key = str(parent["parent_family_key"])
        family_map[case_id] = family_key
        fold_dir = ROOT / f"jiayifilter/model_ready/connected_cv_v10/primary/fold_{fold}"
        pair_split = pd.read_parquet(
            fold_dir / "splits/pair_parent_family_split.parquet",
            columns=["pair_id", "parent_entity", "modified_entity", "split", "pair_quality", "pair_model_ready"],
        )
        fold_predictions = predictions[
            predictions["split"].eq("test")
            & predictions["cv_fold"].eq(fold)
            & predictions["target_family_head"].eq(case["target_family"])
        ]
        for candidate in case["candidates"]:
            candidate_id = candidate["candidate_id"]
            modified = _unique_entity(candidate["isomeric_smiles"], by_smiles, candidate_id)
            modified_id = int(modified["peptide_id"])
            matching = fold_predictions[
                fold_predictions["source_peptide_id"].eq(parent_id)
                & fold_predictions["target_peptide_id"].eq(modified_id)
            ]
            if matching.empty:
                raise ValueError(f"{case_id}/{candidate_id}: no routed test OOF prediction")
            matching_pairs = pair_split[
                pair_split["parent_entity"].eq(parent["chemical_entity_key"])
                & pair_split["modified_entity"].eq(modified["chemical_entity_key"])
                & pair_split["split"].eq("test")
                & pair_split["pair_quality"].eq("A")
                & pair_split["pair_model_ready"].fillna(False)
            ]
            valid_pair_ids = set(matching_pairs["pair_id"].astype(str))
            if not valid_pair_ids or not set(matching["pair_id"].astype(str)).issubset(valid_pair_ids):
                raise ValueError(f"{case_id}/{candidate_id}: scored pair is not an eligible routed test pair")
            probability_rows = matching[list(SCORE_COLUMNS)].to_numpy(dtype=float)
            if not np.isfinite(probability_rows).all() or np.any(probability_rows < 0):
                raise ValueError(f"{case_id}/{candidate_id}: invalid class probabilities")
            if not np.allclose(probability_rows.sum(axis=1), 1.0, rtol=0, atol=1e-5):
                raise ValueError(f"{case_id}/{candidate_id}: class probabilities do not sum to one")
            spread = float(np.max(np.abs(probability_rows - probability_rows.mean(axis=0))))
            if spread > 1e-5:
                raise ValueError(f"{case_id}/{candidate_id}: duplicate pair scores are not equivalent")
            max_duplicate_spread = max(max_duplicate_spread, spread)
            mean_probabilities = probability_rows.mean(axis=0)
            score_key = f"{case_id}::{candidate_id}"
            scored[score_key] = {
                "case_id": case_id,
                "candidate_id": candidate_id,
                "outer_test_fold": fold,
                "p_improve": float(mean_probabilities[0]),
                "p_neutral": float(mean_probabilities[1]),
                "p_worsen": float(mean_probabilities[2]),
                "objective_delta": float(mean_probabilities[0] - mean_probabilities[2]),
                "equivalent_oof_row_count": int(len(matching)),
                "oof_pair_ids": sorted(set(matching["pair_id"].astype(str))),
            }
            source_row_count += len(matching)

    if len(scored) != 97:
        raise ValueError(f"expected 97 routed candidate scores, found {len(scored)}")
    score_path = run_dir / "private/evaluator_scores.json"
    write_json(score_path, {"scores": scored}, private=True)

    orders = {
        f"{repeat}:{case['case_id']}": [
            item["candidate_id"]
            for item in sorted(
                case["candidates"],
                key=lambda item: (
                    hashlib.sha256(
                        f"{repeat}:{case['case_id']}:{item['candidate_id']}".encode("utf-8")
                    ).hexdigest(),
                    item["candidate_id"],
                ),
            )
        ]
        for repeat in REPEATS
        for case in cases
    }
    if len(set(family_map.values())) != 2:
        raise ValueError("the v2 cases must map to exactly two parent families")
    base_config = PlannerModelConfig.from_env()
    base_config = replace(base_config, base_url=_normalized_base_url(base_config.base_url))
    base_config.validate()
    if base_config.transport != "direct":
        raise ValueError("v2 execution requires direct planner transport")
    prompt_payload = {
        "prompt_version": PROMPT_VERSION,
        "system_prompt": SYSTEM_PROMPT,
        "user_payload_fields": [
            "case_id", "target_family", "round", "parent", "round_1_selected_ids",
            "remaining_candidates", "feedback",
        ],
        "candidate_fields": ["candidate_id", "isomeric_smiles", "sequence_anchor"],
        "response_schema": "candidate_ids: array of exactly two distinct legal IDs (validated locally)",
    }
    write_json(run_dir / "prompt_templates.json", prompt_payload, private=True)
    route_file = BENCH / "evaluator/fold_routes.json"
    effective_config = {
        "dataset_id": "ampmodify_blind_feedback_benchmark_v2",
        "prepared_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "requested_model": base_config.model,
        "transport": base_config.transport,
        "endpoint": _sanitized_endpoint(base_config.base_url),
        "temperature": 1.0,
        "top_p": 1.0,
        "seed_rule": "repeat_id",
        "repeat_ids": list(REPEATS),
        "max_output_tokens": 512,
        "timeout_seconds": base_config.timeout_seconds,
        "reasoning_effort": base_config.reasoning_effort,
        "schema_strict": False,
        "web_or_tool_access": False,
        "prompt_version": PROMPT_VERSION,
        "prompt_file_sha256": sha256(run_dir / "prompt_templates.json"),
        "candidate_order_sha256": hashlib.sha256(
            json.dumps(orders, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "candidate_orders": orders,
        "evaluator": "Ours-v8 cmp06_v8 Table B binary, seed 20260729",
        "evaluator_source": "single routed-fold test rows from connected_cv_v10 OOF output",
        "evaluator_score_sha256": sha256(score_path),
        "oof_predictions_sha256": sha256(prediction_path),
        "route_file_sha256": sha256(route_file),
        "checkpoint_hashes": {
            str(item["outer_test_fold"]): item["checkpoint_sha256"]
            for item in route_data["case_routes"]
        },
        "score_audit": {
            "candidate_score_count": len(scored),
            "oof_source_row_count": source_row_count,
            "maximum_duplicate_probability_spread": max_duplicate_spread,
            "duplicate_aggregation": "mean within the same routed fold, peptide pair, and target head only",
        },
        "parent_family_keys_by_case": family_map,
    }
    write_json(run_dir / "frozen_config.json", effective_config, private=True)
    print(json.dumps({
        "run_dir": str(run_dir),
        "scores": len(scored),
        "source_rows": source_row_count,
        "max_duplicate_spread": max_duplicate_spread,
        "requested_model": base_config.model,
        "endpoint": effective_config["endpoint"],
        "config_sha256": sha256(run_dir / "frozen_config.json"),
    }, ensure_ascii=False))


def _user_payload(
    case: dict[str, Any],
    candidates_by_id: dict[str, dict[str, Any]],
    remaining_ids: list[str],
    *,
    round_number: int,
    round1_ids: list[str],
    feedback: dict[str, Any],
    correction: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "case_id": case["case_id"],
        "target_family": case["target_family"],
        "round": round_number,
        "parent": {
            "isomeric_smiles": case["parent"]["isomeric_smiles"],
            "sequence_anchor": case["parent"]["sequence_anchor"],
        },
        "round_1_selected_ids": round1_ids,
        "remaining_candidates": [
            {
                "candidate_id": candidate_id,
                "isomeric_smiles": candidates_by_id[candidate_id]["isomeric_smiles"],
                "sequence_anchor": candidates_by_id[candidate_id]["sequence_anchor"],
            }
            for candidate_id in remaining_ids
        ],
        "feedback": feedback,
    }
    if correction:
        payload["format_correction"] = correction
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _response_schema(legal_ids: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "candidate_ids": {
                "type": "array",
                "items": {"type": "string", "enum": legal_ids},
            }
        },
        "required": ["candidate_ids"],
        "additionalProperties": False,
    }


def _valid_ids(payload: Any, legal_ids: list[str]) -> list[str] | None:
    if not isinstance(payload, dict):
        return None
    values = payload.get("candidate_ids")
    if (
        not isinstance(values, list)
        or len(values) != 2
        or any(not isinstance(item, str) for item in values)
        or len(set(values)) != 2
        or any(item not in legal_ids for item in values)
    ):
        return None
    return list(values)


def _salvage_ids(payload: Any, legal_ids: list[str]) -> list[str]:
    if not isinstance(payload, dict) or not isinstance(payload.get("candidate_ids"), list):
        return []
    raw = payload["candidate_ids"]
    valid = list(dict.fromkeys(item for item in raw if isinstance(item, str) and item in legal_ids))
    return valid if len(valid) <= 2 else []


def run(run_dir: Path) -> None:
    config_path = run_dir / "frozen_config.json"
    score_path = run_dir / "private/evaluator_scores.json"
    if not config_path.is_file() or not score_path.is_file():
        raise FileNotFoundError("run is not prepared; run the prepare command first")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if sha256(score_path) != config["evaluator_score_sha256"]:
        raise ValueError("prepared evaluator scores changed after freeze")
    if sha256(run_dir / "prompt_templates.json") != config["prompt_file_sha256"]:
        raise ValueError("prompt template changed after freeze")
    if config["requested_model"] != PlannerModelConfig.from_env().model:
        raise ValueError("requested model differs from frozen configuration")
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is required")
    if (run_dir / "LOCKED.json").exists() or (run_dir / "model_calls.jsonl").exists():
        raise FileExistsError("run already started; refusing to append or overwrite")
    (run_dir / "feedback_selections.jsonl").touch(mode=0o600)
    (run_dir / "no_feedback_selections.jsonl").touch(mode=0o600)

    cases = json.loads((BENCH / "planner/cases.json").read_text(encoding="utf-8"))["cases"]
    case_by_id = {case["case_id"]: case for case in cases}
    scores = json.loads(score_path.read_text(encoding="utf-8"))["scores"]
    base = PlannerModelConfig.from_env()
    base = replace(base, base_url=_normalized_base_url(base.base_url))
    base = replace(
        base,
        temperature=float(config["temperature"]),
        top_p=float(config["top_p"]),
        max_output_tokens=int(config["max_output_tokens"]),
        schema_strict=bool(config["schema_strict"]),
    )
    calls_path = run_dir / "model_calls.jsonl"
    call_count = 0

    def request(
        *,
        case: dict[str, Any],
        repeat: int,
        round_number: int,
        arm: str,
        user_prompt: str,
        legal_ids: list[str],
        request_index: int,
    ) -> dict[str, Any] | None:
        nonlocal call_count
        call_count += 1
        attempt = 0
        transport_errors: list[str] = []
        while True:
            attempt += 1
            client = DirectPlannerModelClient(replace(base, seed=repeat))
            try:
                result = client.complete_json(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    schema=_response_schema(legal_ids),
                    schema_name="blind_candidate_selection",
                )
                record = {
                    "request_index": request_index,
                    "case_id": case["case_id"],
                    "repeat_id": repeat,
                    "round": round_number,
                    "arm": arm,
                    "attempt": attempt,
                    "requested_model": base.model,
                    "seed": repeat,
                    "temperature": base.temperature,
                    "top_p": base.top_p,
                    "system_prompt": SYSTEM_PROMPT,
                    "user_prompt": user_prompt,
                    "legal_candidate_ids": legal_ids,
                    "response_payload": dict(result.payload),
                    "response_id": result.response_id,
                    "response_model": result.response_model,
                    "usage": result.usage,
                    "transport_errors": transport_errors,
                    "status": "response_received",
                }
                append_jsonl(calls_path, record)
                return dict(result.payload)
            except PlannerModelError as exc:
                if exc.transient and attempt < 3:
                    transport_errors.append(str(exc)[:500])
                    time.sleep(2 * attempt)
                    continue
                append_jsonl(calls_path, {
                    "request_index": request_index,
                    "case_id": case["case_id"],
                    "repeat_id": repeat,
                    "round": round_number,
                    "arm": arm,
                    "attempt": attempt,
                    "requested_model": base.model,
                    "seed": repeat,
                    "system_prompt": SYSTEM_PROMPT,
                    "user_prompt": user_prompt,
                    "legal_candidate_ids": legal_ids,
                    "transport_errors": transport_errors,
                    "error": str(exc)[:1000],
                    "status": "response_format_error" if "structured JSON" in str(exc) else "transport_error",
                })
                if "structured JSON" in str(exc):
                    return None
                raise

    index = 0
    for repeat in REPEATS:
        for case in cases:
            case_id = case["case_id"]
            candidates = {item["candidate_id"]: item for item in case["candidates"]}
            order = config["candidate_orders"][f"{repeat}:{case_id}"]
            first_prompt = _user_payload(
                case, candidates, order, round_number=1, round1_ids=[],
                feedback={"available": False, "predictions": []},
            )
            index += 1
            first_result = request(
                case=case, repeat=repeat, round_number=1, arm="shared",
                user_prompt=first_prompt, legal_ids=order, request_index=index,
            )
            first_ids = _valid_ids(first_result, order)
            if first_ids is None:
                shared_status = "first_round_failure"
                first_ids = []
            else:
                shared_status = "ok"

            arm_records: dict[str, dict[str, Any]] = {}
            for arm in ("feedback", "no_feedback"):
                if shared_status != "ok":
                    arm_records[arm] = {
                        "case_id": case_id,
                        "repeat_id": repeat,
                        "first_round_status": shared_status,
                        "round1_ids": [],
                        "round2_ids": [],
                        "round2_status": "not_run",
                    }
                    continue
                remaining = [candidate_id for candidate_id in order if candidate_id not in first_ids]
                if arm == "feedback":
                    feedback_data = {
                        "available": True,
                        "predictions": [
                            {
                                "candidate_id": candidate_id,
                                "p_improve": scores[f"{case_id}::{candidate_id}"]["p_improve"],
                                "p_neutral": scores[f"{case_id}::{candidate_id}"]["p_neutral"],
                                "p_worsen": scores[f"{case_id}::{candidate_id}"]["p_worsen"],
                                "objective_delta": scores[f"{case_id}::{candidate_id}"]["objective_delta"],
                            }
                            for candidate_id in first_ids
                        ],
                    }
                else:
                    feedback_data = {"available": False, "predictions": []}
                prompt = _user_payload(
                    case, candidates, remaining, round_number=2, round1_ids=first_ids,
                    feedback=feedback_data,
                )
                index += 1
                result = request(
                    case=case, repeat=repeat, round_number=2, arm=arm,
                    user_prompt=prompt, legal_ids=remaining, request_index=index,
                )
                picks = _valid_ids(result, remaining)
                if picks is not None:
                    round2_status = "ok"
                else:
                    correction = (
                        "Your previous response was invalid. Return exactly two distinct IDs "
                        "from the remaining_candidates list and no other content."
                    )
                    corrected_prompt = _user_payload(
                        case, candidates, remaining, round_number=2, round1_ids=first_ids,
                        feedback=feedback_data, correction=correction,
                    )
                    index += 1
                    corrected = request(
                        case=case, repeat=repeat, round_number=2, arm=arm,
                        user_prompt=corrected_prompt, legal_ids=remaining, request_index=index,
                    )
                    picks = _valid_ids(corrected, remaining)
                    if picks is not None:
                        round2_status = "corrected"
                    else:
                        picks = _salvage_ids(corrected, remaining)
                        round2_status = "partial_after_correction" if picks else "empty_after_correction"
                arm_records[arm] = {
                    "case_id": case_id,
                    "repeat_id": repeat,
                    "first_round_status": shared_status,
                    "round1_ids": first_ids,
                    "round2_ids": picks,
                    "round2_status": round2_status,
                }

            for arm, filename in (
                ("feedback", "feedback_selections.jsonl"),
                ("no_feedback", "no_feedback_selections.jsonl"),
            ):
                append_jsonl(run_dir / filename, arm_records[arm])
            print(json.dumps({
                "completed": f"{repeat}:{case_id}",
                "first_round": shared_status,
                "feedback_round2_filled": len(arm_records["feedback"]["round2_ids"]),
                "no_feedback_round2_filled": len(arm_records["no_feedback"]["round2_ids"]),
                "requests": call_count,
            }, ensure_ascii=False), flush=True)

    feedback_path = run_dir / "feedback_selections.jsonl"
    no_feedback_path = run_dir / "no_feedback_selections.jsonl"
    expected = len(cases) * len(REPEATS)
    for path in (feedback_path, no_feedback_path):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        if len(rows) != expected:
            raise ValueError(f"{path.name}: expected {expected} rows, found {len(rows)}")
    feedback_rows = [json.loads(line) for line in feedback_path.read_text(encoding="utf-8").splitlines() if line]
    no_feedback_rows = [json.loads(line) for line in no_feedback_path.read_text(encoding="utf-8").splitlines() if line]
    no_feedback_index = {(row["case_id"], row["repeat_id"]): row for row in no_feedback_rows}
    for row in feedback_rows:
        other = no_feedback_index[(row["case_id"], row["repeat_id"])]
        if row["round1_ids"] != other["round1_ids"] or row["first_round_status"] != other["first_round_status"]:
            raise ValueError("shared first-round selections differ between arms")
    lock = {
        "status": "LOCKED",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "expected_case_repeat_pairs": expected,
        "first_round_failures": sum(row["first_round_status"] != "ok" for row in feedback_rows),
        "request_count": call_count,
        "requested_models": [config["requested_model"]],
        "returned_models": sorted({
            json.loads(line).get("response_model")
            for line in calls_path.read_text(encoding="utf-8").splitlines()
            if line and json.loads(line).get("response_model")
        }),
        "sha256": {
            "frozen_config.json": sha256(config_path),
            "prompt_templates.json": sha256(run_dir / "prompt_templates.json"),
            "private/evaluator_scores.json": sha256(score_path),
            "model_calls.jsonl": sha256(calls_path),
            "feedback_selections.jsonl": sha256(feedback_path),
            "no_feedback_selections.jsonl": sha256(no_feedback_path),
        },
    }
    write_json(run_dir / "LOCKED.json", lock, private=True)
    print(json.dumps({
        "status": lock["status"],
        "request_count": call_count,
        "first_round_failures": lock["first_round_failures"],
        "returned_models": lock["returned_models"],
        "lock_sha256": sha256(run_dir / "LOCKED.json"),
    }, ensure_ascii=False))


def preflight(run_dir: Path) -> None:
    config_path = run_dir / "frozen_config.json"
    score_path = run_dir / "private/evaluator_scores.json"
    if not config_path.is_file() or not score_path.is_file():
        raise FileNotFoundError("prepare the run before API preflight")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if sha256(score_path) != config["evaluator_score_sha256"]:
        raise ValueError("prepared evaluator scores changed after freeze")
    if config.get("preflight"):
        raise FileExistsError("API preflight is already recorded")
    if (run_dir / "model_calls.jsonl").exists() or (run_dir / "LOCKED.json").exists():
        raise FileExistsError("planner experiment has already started")
    base = PlannerModelConfig.from_env()
    base = replace(base, base_url=_normalized_base_url(base.base_url))
    if base.model != config["requested_model"] or not base.api_key:
        raise ValueError("API model/key does not match the prepared run")
    base = replace(
        base,
        temperature=float(config["temperature"]),
        top_p=float(config["top_p"]),
        max_output_tokens=int(config["max_output_tokens"]),
        schema_strict=bool(config["schema_strict"]),
        seed=REPEATS[0],
    )
    result = DirectPlannerModelClient(base).complete_json(
        system_prompt="Return the requested JSON object. This connectivity test is not part of the experiment.",
        user_prompt='{"connectivity_test":true}',
        schema={
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        },
        schema_name="blind_feedback_preflight",
    )
    if result.payload.get("ok") is not True:
        raise ValueError("API preflight returned an unexpected payload")
    preflight_result = {
        "status": "passed",
        "requested_model": base.model,
        "response_model": result.response_model,
        "response_id": result.response_id,
        "usage": result.usage,
        "seed": base.seed,
        "temperature": base.temperature,
        "top_p": base.top_p,
        "note": "synthetic connectivity check; excluded from experiment analyses",
    }
    write_json(run_dir / "preflight.json", preflight_result, private=True)
    config["preflight"] = {
        "status": "passed",
        "response_model": result.response_model,
        "response_id": result.response_id,
        "usage": result.usage,
        "synthetic_only": True,
    }
    write_json(config_path, config, private=True)
    print(json.dumps(preflight_result, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--run-dir", required=True)
    preflight_parser = sub.add_parser("preflight")
    preflight_parser.add_argument("--run-dir", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    target = run_path(args.run_dir)
    if args.command == "prepare":
        prepare(target)
    elif args.command == "preflight":
        preflight(target)
    else:
        run(target)


if __name__ == "__main__":
    main()
