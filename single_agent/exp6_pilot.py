"""Audited, bounded open-model pilot using the real single-agent planner prompts."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import io
import json
import os
import tempfile
import time
import uuid
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from generation.validator import LocalSchemaValidator
from single_agent.executor import AgentExecutor
from single_agent.hybrid import ActionFormatter, HybridPlanner
from single_agent.model_client import (
    DirectPlannerModelClient, PlannerModelConfig, decode_sse_response,
)
from single_agent.planner import PlannerAction, PlannerConfig
from single_agent.policy import PlannerPolicy, PolicyController
from single_agent.reasoner import (
    LLMReasoner, LLMReasonerConfig, REASONER_SCHEMA_PATH, ReasonerDecision,
    normalize_planner_aliases,
)
from single_agent.reviewer_repro_setup import prepare
from single_agent.state import DesignState, StateStore


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "C2": "case2_r4f4_state.json",
    "C5": "case5_cga_n9_state.json",
    "C8": "case8_idr_1018_state.json",
    "C9": "case9_ac_pmap_12_24_state.json",
}
MODELS = ("deepseek-ai/DeepSeek-V4.1-Flash", "Qwen/Qwen3.8-27B")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


class AuditedPlannerClient:
    def __init__(
        self, config: PlannerModelConfig, output: Path, *, recover_json_preamble: bool = False,
        normalize_payload_aliases: bool = False,
        alias_version: str = "v1",
        request_slot_dir: Path | None = None,
        request_slots: int = 0,
        request_interval_seconds: float = 0,
        http_retry_limit: int = 0,
        timeout_retry_limit: int = 0,
    ) -> None:
        self.client = DirectPlannerModelClient(config)
        self.output = output
        self.recover_json_preamble = recover_json_preamble
        self.normalize_payload_aliases = normalize_payload_aliases
        if alias_version not in {"v1", "v2"}:
            raise ValueError("alias_version must be 'v1' or 'v2'")
        self.alias_version = alias_version
        if (request_slots < 0 or request_interval_seconds < 0 or
                http_retry_limit < 0 or timeout_retry_limit < 0):
            raise ValueError("request slots, interval, and retry limit must be non-negative")
        if (request_slots or request_interval_seconds) and request_slot_dir is None:
            raise ValueError("request_slot_dir is required when request pacing is enabled")
        self.request_slot_dir = request_slot_dir
        self.request_slots = request_slots
        self.request_interval_seconds = request_interval_seconds
        self.http_retry_limit = http_retry_limit
        self.timeout_retry_limit = timeout_retry_limit
        if normalize_payload_aliases and not config.model.startswith("Qwen/"):
            raise ValueError("Planner alias normalization is currently scoped to Qwen models")
        self.records: list[dict[str, Any]] = []
        self.validator = LocalSchemaValidator()
        self.state: DesignState | None = None
        self.policy: PlannerPolicy | None = None
        self.formatter = ActionFormatter()

    def complete_json(
        self, *, system_prompt: str, user_prompt: str,
        schema: dict[str, Any], schema_name: str,
    ) -> Any:
        record: dict[str, Any] = {
            "call_index": len(self.records) + 1,
            "schema_name": schema_name,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "state_fingerprint": self.state.fingerprint() if self.state else None,
            "stream": self.client.config.stream,
        }
        original_urlopen = urllib.request.urlopen

        def capture(request: urllib.request.Request, *, timeout: int) -> io.BytesIO:
            http_retries = 0
            timeout_retries = 0
            while True:
                started = time.monotonic()
                request_trace_id = uuid.uuid4().hex if self.client.config.stream else None
                if request_trace_id:
                    request.add_header("X-Trace-Id", request_trace_id)
                try:
                    with _planner_request_slot(self.request_slot_dir, self.request_slots):
                        _pace_planner_request(
                            self.request_slot_dir, self.request_interval_seconds,
                        )
                        started = time.monotonic()
                        with original_urlopen(request, timeout=timeout) as response:
                            response_headers = getattr(response, "headers", {})
                            provider_trace_id = (
                                response_headers.get("x-siliconcloud-trace-id")
                                or response_headers.get("x-trace-id")
                            )
                            if self.client.config.stream:
                                chunks = []
                                first_data_seconds = None
                                while True:
                                    chunk = response.readline()
                                    if not chunk:
                                        break
                                    chunks.append(chunk)
                                    if first_data_seconds is None and chunk.startswith(b"data:"):
                                        first_data_seconds = round(time.monotonic() - started, 3)
                                body = b"".join(chunks)
                                record.setdefault("stream_attempts", []).append({
                                    "request_trace_id": request_trace_id,
                                    "provider_trace_id": provider_trace_id,
                                    "status": "RESPONSE_RECEIVED",
                                    "elapsed_seconds": round(time.monotonic() - started, 3),
                                    "first_data_seconds": first_data_seconds,
                                    "response_bytes": len(body),
                                })
                            else:
                                body = response.read()
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code not in {429, 500, 502, 503, 504} or http_retries >= self.http_retry_limit:
                        raise
                    retry_errors = record.setdefault("http_retry_errors", [])
                    retry_after_header = (
                        exc.headers.get("Retry-After") if exc.headers is not None else None
                    )
                    try:
                        delay = float(retry_after_header) if retry_after_header is not None else None
                    except (TypeError, ValueError):
                        delay = None
                    if delay is None:
                        delay = min(180, 60 * (2 ** http_retries)) if exc.code == 429 else min(30, 2 ** http_retries)
                    retry_errors.append({
                        "status": exc.code,
                        "retry_after_seconds": delay,
                        "body": exc.read().decode("utf-8", errors="replace")[:500],
                    })
                    http_retries += 1
                    exc.close()
                    time.sleep(delay)
                except (TimeoutError, urllib.error.URLError) as exc:
                    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                    is_timeout = isinstance(reason, TimeoutError)
                    if self.client.config.stream:
                        record.setdefault("stream_attempts", []).append({
                            "request_trace_id": request_trace_id,
                            "provider_trace_id": None,
                            "status": "TIMEOUT" if is_timeout else "TRANSPORT_ERROR",
                            "elapsed_seconds": round(time.monotonic() - started, 3),
                        })
                    if not is_timeout or timeout_retries >= self.timeout_retry_limit:
                        raise
                    delay = min(30, 2 ** timeout_retries)
                    record.setdefault("timeout_retry_errors", []).append({
                        "error": f"{type(exc).__name__}: {exc}"[:1000],
                        "elapsed_seconds": round(time.monotonic() - started, 2),
                        "retry_after_seconds": delay,
                        "request_trace_id": request_trace_id,
                    })
                    timeout_retries += 1
                    time.sleep(delay)
            try:
                if self.client.config.stream:
                    raw, stream_metrics = decode_sse_response(body)
                    record["stream_metrics"] = stream_metrics
                else:
                    raw = json.loads(body)
                record["response_model"] = raw.get("model")
                record["response_id"] = raw.get("id")
                record["usage"] = raw.get("usage")
                choice = raw["choices"][0]
                record["finish_reason"] = choice.get("finish_reason")
                record["raw_content"] = choice["message"].get("content")
                if self.recover_json_preamble and isinstance(record["raw_content"], str):
                    recovered = recover_prefixed_json(record["raw_content"])
                    if recovered is not None:
                        record["transport_recovery"] = "single_json_object_after_preamble"
                        choice["message"]["content"] = recovered
                        body = json.dumps(raw, ensure_ascii=False).encode("utf-8")
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                record["response_capture_error"] = f"{type(exc).__name__}: {exc}"
            return io.BytesIO(body)

        try:
            with patch("single_agent.model_client.urllib.request.urlopen", side_effect=capture):
                result = self.client.complete_json(
                    system_prompt=system_prompt, user_prompt=user_prompt,
                    schema=schema, schema_name=schema_name,
                )
            raw_payload = dict(result.payload)
            record["parsed_payload"] = raw_payload
            raw_issues = self.validator.validate(raw_payload, REASONER_SCHEMA_PATH)
            payload = raw_payload
            if self.normalize_payload_aliases:
                payload, changes = normalize_planner_aliases(
                    raw_payload, rated_status_alias=self.alias_version == "v2",
                )
                record["normalization_changes"] = list(changes)
                record["normalized_payload"] = payload
            issues = self.validator.validate(payload, REASONER_SCHEMA_PATH)
            record["raw_schema_issues"] = [issue.as_dict() for issue in raw_issues]
            record["schema_issues"] = [issue.as_dict() for issue in issues]
            try:
                decision = ReasonerDecision.from_dict(payload)
                record["semantic_valid"] = True
                if self.state is not None and self.policy is not None:
                    self.formatter.format(decision, self.state, self.policy)
                    record["policy_valid"] = True
            except (TypeError, ValueError, KeyError, AttributeError) as exc:
                record["semantic_or_policy_error"] = f"{type(exc).__name__}: {exc}"
                record["policy_valid"] = False
            record["status"] = "VALID" if not issues and record.get("policy_valid") else "INVALID"
            return replace(result, payload=payload)
        except Exception as exc:
            record["status"] = "ERROR"
            record["error"] = f"{type(exc).__name__}: {exc}"[:1000]
            raise
        finally:
            self.records.append(record)
            write_json(self.output, self.records)


@contextlib.contextmanager
def _planner_request_slot(lock_dir: Path | None, slots: int):
    if not slots or lock_dir is None:
        yield
        return

    lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    while True:
        for index in range(slots):
            descriptor = os.open(lock_dir / f"slot-{index}.lock", os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(descriptor)
                continue
            try:
                yield
            finally:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
                os.close(descriptor)
            return
        time.sleep(0.1)


def _pace_planner_request(lock_dir: Path | None, interval_seconds: float) -> None:
    if interval_seconds <= 0 or lock_dir is None:
        return
    lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(lock_dir / "request-rate.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        raw = os.read(descriptor, 128).decode("ascii", errors="ignore").strip()
        try:
            previous_start = float(raw)
        except ValueError:
            previous_start = 0.0
        wait_seconds = interval_seconds - (time.monotonic() - previous_start)
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        os.lseek(descriptor, 0, os.SEEK_SET)
        os.ftruncate(descriptor, 0)
        os.write(descriptor, f"{time.monotonic():.9f}".encode("ascii"))
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def recover_prefixed_json(content: str) -> str | None:
    """Accept only one complete JSON object after a non-JSON prefix, with no suffix."""
    if not content or content.lstrip().startswith("{"):
        return None
    start = content.find("{")
    if start < 0:
        return None
    try:
        value, end = json.JSONDecoder().raw_decode(content, start)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or content[end:].strip():
        return None
    return json.dumps(value, ensure_ascii=False)


def run_case(
    case: str, model: str, seed: int, output: Path, proposal_limit: int,
    *, state_source: Path | None = None,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"pilot output already exists: {output}")
    output.mkdir(mode=0o700, parents=True)
    os.environ["AMP_PLANNER_MODEL"] = model
    os.environ["AMP_GENERATION_MODEL"] = model
    os.environ["AMP_PLANNER_SEED"] = str(seed)
    os.environ["AMP_PLANNER_TEMPERATURE"] = "1.0"
    os.environ["AMP_PLANNER_TOP_P"] = "1.0"
    source = ROOT / "single_agent" / "examples" / SOURCES[case]
    if state_source is None:
        info = prepare(case, source, output / "initial-state.json", seed)
    else:
        resumed = StateStore.load(state_source)
        if resumed.task.source_sequence != StateStore.load(source).task.source_sequence:
            raise ValueError(f"resumed state does not belong to {case}")
        if resumed.candidates.candidates:
            raise ValueError("pilot may resume only an analyzed state with no candidates")
        StateStore.save(output / "initial-state.json", resumed)
        info = {
            "case_id": case, "seed": seed, "source_state": str(state_source),
            "initial_state_fingerprint": resumed.fingerprint(),
            "resumed_iteration": resumed.search.iteration,
            "max_iterations": resumed.search.budget.max_iterations,
            "tool_call_budget_remaining": resumed.search.budget.tool_calls_remaining,
            "planner_model": model, "temperature": 1.0, "top_p": 1.0,
        }
    state = StateStore.load(output / "initial-state.json")
    config = replace(
        PlannerModelConfig.from_env(), timeout_seconds=120, schema_strict=True,
        enable_thinking=False if model.startswith("Qwen/") else None,
    )
    if config.transport != "direct" or not config.api_key:
        raise ValueError("pilot requires a direct transport and an API key")
    client = AuditedPlannerClient(config, output / "model-calls.json")
    policy_config = PlannerConfig(
        diversity_threshold=0.30, max_uncertainty=1.0, stagnation_limit=50,
        generate_budget=20, refine_budget=20, diversify_budget=20,
    )
    planner = HybridPlanner(
        LLMReasoner(client, config=LLMReasonerConfig(schema_hint=True)),
        policy_controller=PolicyController(policy_config),
    )
    report: dict[str, Any] = {
        "config": info, "model": model, "seed": seed,
        "proposal_limit": proposal_limit, "steps": [], "status": "STARTED",
        "planner_settings": {
            "schema_strict": config.schema_strict,
            "schema_hint": planner.reasoner.config.schema_hint,
            "enable_thinking": config.enable_thinking,
            "timeout_seconds": config.timeout_seconds,
            "max_output_tokens": config.max_output_tokens,
        },
    }
    write_json(output / "pilot-report.json", report)
    executor = AgentExecutor()
    try:
        for _ in range(3):
            client.state = state
            client.policy = planner.policy(state)
            first_call = len(client.records)
            decision = planner.plan(state)
            calls = client.records[first_call:]
            if not calls or calls[-1]["status"] != "VALID":
                report["status"] = "INVALID_MODEL_OUTPUT"
                break
            action = decision.action
            if action in {PlannerAction.GENERATE, PlannerAction.REFINE, PlannerAction.DIVERSIFY}:
                decision = replace(decision, generation_budget=min(decision.generation_budget, proposal_limit))
            result = executor.execute(state, decision, checkpoint_path=output / "final-state.json")
            state = result.state
            report["steps"].append({
                "action": action.value,
                "model_call_indices": [item["call_index"] for item in calls],
                "tool_statuses": {tool.name: tool.status for tool in result.tool_results},
                "generated": state.search.candidate_statistics.num_generated,
                "valid": state.search.candidate_statistics.num_valid,
                "qualified": state.search.candidate_statistics.num_qualified,
                "state_fingerprint": state.fingerprint(),
            })
            report["status"] = "COMPLETED_GENERATION" if action in {
                PlannerAction.GENERATE, PlannerAction.REFINE, PlannerAction.DIVERSIFY,
            } else "STOPPED" if result.terminal else "ANALYZED"
            if report["status"] != "ANALYZED":
                break
        else:
            report["status"] = "STEP_LIMIT_REACHED"
    except Exception as exc:
        report["status"] = "FAILED"
        report["error"] = f"{type(exc).__name__}: {exc}"[:1500]
    finally:
        report["model_calls"] = len(client.records)
        report["invalid_or_error_calls"] = sum(item["status"] != "VALID" for item in client.records)
        write_json(output / "pilot-report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(SOURCES), default="C2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--proposal-limit", type=int, default=2)
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--state-source", type=Path, help="resume an analyzed case state without candidates")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/model_comparison/pilot_real_prompts"))
    args = parser.parse_args()
    if args.proposal_limit < 1 or args.proposal_limit > 3:
        parser.error("proposal-limit must be between 1 and 3")
    for model in args.model or MODELS:
        output = args.output_root / f"{args.case}_seed{args.seed}_{model.replace('/', '_')}"
        report = run_case(
            args.case, model, args.seed, output, args.proposal_limit,
            state_source=args.state_source,
        )
        print(json.dumps({
            "model": model, "case": args.case, "status": report["status"],
            "model_calls": report["model_calls"],
            "invalid_or_error_calls": report["invalid_or_error_calls"],
            "steps": report["steps"], "error": report.get("error"), "output": str(output),
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
