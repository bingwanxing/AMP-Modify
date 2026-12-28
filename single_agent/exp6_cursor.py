"""Cursor CLI Agent transport for the separate Exp-6 model-comparison run."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from single_agent.exp6_benchmark import (
    BENCHMARK_SOURCES,
    POLICY_CONFIG,
    SEEDS,
    SOURCES,
    AuditedHybridPlanner,
    OUTPUT_ROOT as SILICONFLOW_OUTPUT_ROOT,
    QWEN35_OUTPUT_ROOT as SILICONFLOW_QWEN35_OUTPUT_ROOT,
    run_directory,
    summarize as summarize_benchmark,
)
from single_agent.exp6_pilot import ROOT, write_json
from single_agent.executor import AgentExecutor
from single_agent.hybrid import ActionFormatter
from single_agent.model_client import PlannerModelError, PlannerModelResult
from single_agent.policy import PolicyController
from single_agent.reasoner import (
    LLMReasoner,
    LLMReasonerConfig,
    REASONER_SCHEMA_PATH,
    ReasonerDecision,
)
from single_agent.state import DesignState, StateStore
from generation.validator import LocalSchemaValidator
from single_agent.exp6_pilot import recover_prefixed_json
from single_agent.reviewer_repro_setup import prepare


OUTPUT_ROOT = ROOT / "outputs" / "model_comparison" / "exp6_cursor_cli"
DEFAULT_CASES = tuple(SOURCES)
DEFAULT_TIMEOUT_SECONDS = 180
FORWARDED_ENV = (
    "PATH", "LANG", "LC_ALL", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
)


def cursor_run_directory(root: Path, model: str, case: str, seed: int) -> Path:
    return run_directory(root, model, case, seed)


def _validate_output_root(root: Path) -> None:
    requested = root.resolve()
    output_base = ROOT / "outputs" / "model_comparison"
    protected_roots = (
        SILICONFLOW_OUTPUT_ROOT,
        SILICONFLOW_QWEN35_OUTPUT_ROOT,
        output_base / "formal_50x150_v5_credit_recovery",
        output_base / "qwen35_50x150_seed42_44_alias_norm_v1",
        output_base / "qwen35_50x150_seed42_44_recovery_v2",
        output_base / "qwen35_schema_probe_20261112_alias_norm_v1",
    )
    protected_roots = tuple(path.resolve() for path in protected_roots)
    if any(
        requested == protected
        or requested in protected.parents
        or protected in requested.parents
        for protected in protected_roots
    ):
        raise ValueError("Cursor Exp-6 output root must remain separate from SiliconFlow Exp-6 outputs")


def _validate_models(models: tuple[str, ...]) -> None:
    if not models or any(not model.strip() for model in models):
        raise ValueError("Cursor model names must be non-empty")
    if len(set(models)) != len(models):
        raise ValueError("Cursor model names must be distinct")
    keys = [model.replace("/", "_") for model in models]
    if len(set(keys)) != len(keys):
        raise ValueError("Cursor model names collide after output-directory normalization")
    if any("\\" in model or any(ord(char) < 32 for char in model) for model in models):
        raise ValueError("Cursor model names cannot contain backslashes or control characters")


def _resolve_cli(binary: str | None = None) -> str:
    requested = binary or os.environ.get("AMP_EXP6_CURSOR_AGENT_BIN")
    candidates = (requested,) if requested else ("agent", "cursor-agent")
    for candidate in candidates:
        if candidate:
            resolved = shutil.which(candidate)
            if resolved:
                return resolved
    raise FileNotFoundError(
        "Cursor CLI not found; install it or set AMP_EXP6_CURSOR_AGENT_BIN to its executable"
    )


def _safe_cli_environment(home: Path) -> dict[str, str]:
    if not os.environ.get("CURSOR_API_KEY"):
        raise ValueError("CURSOR_API_KEY is required for the Cursor CLI Exp-6 runner")
    environment = {name: os.environ[name] for name in FORWARDED_ENV if os.environ.get(name)}
    environment.update({
        "HOME": str(home),
    })
    return environment


def _write_isolated_cli_config(home: Path) -> None:
    config_dir = home / ".cursor"
    config_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    config = {
        "version": 1,
        "editor": {"vimMode": False},
        "permissions": {
            "allow": [],
            "deny": [
                "Shell(*)", "Read(*)", "Read(**)", "Read(/**)",
                "Write(*)", "Write(**)", "Write(/**)",
                "WebFetch(*)", "Mcp(*:*)",
            ],
        },
    }
    path = config_dir / "cli-config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    path.chmod(0o600)


def _redact_secret(value: str) -> str:
    key = os.environ.get("CURSOR_API_KEY")
    return value.replace(key, "[REDACTED]") if key else value


def _planner_prompt(
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    schema_name: str,
) -> str:
    return "\n\n".join((
        "You are answering one isolated planner request for an experiment. Do not use tools, "
        "inspect files, search the web, execute commands, or modify files. Return exactly one "
        "JSON object and no surrounding prose.",
        f"PLANNER SYSTEM INSTRUCTIONS ({schema_name}):\n{system_prompt}",
        f"PLANNER REQUEST:\n{user_prompt}",
        "Required JSON Schema:\n" + json.dumps(schema, ensure_ascii=True, sort_keys=True),
    ))


def _extract_payload(text: str) -> tuple[dict[str, Any], str | None]:
    stripped = text.strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        value = None
    if isinstance(value, Mapping):
        return dict(value), None

    fenced = stripped
    if fenced.startswith("```json") or fenced.startswith("```JSON"):
        fenced = fenced.split("\n", 1)[-1]
        if fenced.endswith("```"):
            fenced = fenced[:-3].strip()
        try:
            value = json.loads(fenced)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, Mapping):
            return dict(value), "json_code_fence"

    recovered = recover_prefixed_json(stripped)
    if recovered is not None:
        value = json.loads(recovered)
        if isinstance(value, Mapping):
            return dict(value), "single_json_object_after_preamble"
    raise PlannerModelError("Cursor CLI result did not contain one JSON object")


class CursorCliPlannerClient:
    """Audited planner client invoking Cursor CLI once per model decision."""

    def __init__(
        self,
        model: str,
        output: Path,
        *,
        cli_binary: str | None = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if not model.strip():
            raise ValueError("Cursor model name must be non-empty")
        if timeout_seconds < 1:
            raise ValueError("Cursor CLI timeout must be positive")
        self.model = model
        self.output = output
        self.cli_binary = _resolve_cli(cli_binary)
        self.timeout_seconds = timeout_seconds
        self.records: list[dict[str, Any]] = []
        self.validator = LocalSchemaValidator()
        self.state: DesignState | None = None
        self.policy = None
        self.formatter = ActionFormatter()

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        schema_name: str,
    ) -> PlannerModelResult:
        record: dict[str, Any] = {
            "call_index": len(self.records) + 1,
            "transport": "cursor_cli_agent_ask",
            "requested_model": self.model,
            "schema_name": schema_name,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "state_fingerprint": self.state.fingerprint() if self.state else None,
            "mode": "ask",
        }
        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="amp-exp6-cursor-") as temporary:
                root = Path(temporary)
                work_dir = root / "workspace"
                home = root / "home"
                work_dir.mkdir(mode=0o700)
                home.mkdir(mode=0o700)
                environment = _safe_cli_environment(home)
                _write_isolated_cli_config(home)
                api_key = os.environ["CURSOR_API_KEY"]
                command = [
                    self.cli_binary, "--api-key", api_key, "-p", "--mode=ask",
                    "--output-format=stream-json", "--model", self.model,
                    _planner_prompt(system_prompt, user_prompt, schema, schema_name),
                ]
                record["cli_command"] = [
                    Path(self.cli_binary).name, "--api-key", "[REDACTED]", *command[3:-1],
                ]
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_seconds,
                    cwd=work_dir,
                    env=environment,
                    check=False,
                )
            record["duration_seconds"] = round(time.monotonic() - started, 3)
            record["return_code"] = result.returncode
            record["cli_stderr"] = _redact_secret(result.stderr[-4000:])
            if result.returncode != 0:
                record["raw_cli_stdout"] = _redact_secret(result.stdout[-8000:])
                raise PlannerModelError(
                    f"Cursor CLI exited with code {result.returncode}: "
                    f"{_redact_secret((result.stderr or result.stdout).strip()[-1200:])}",
                    transient=result.returncode in {124, 137},
                )

            try:
                events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
            except json.JSONDecodeError as exc:
                record["raw_cli_stdout"] = _redact_secret(result.stdout[-8000:])
                raise PlannerModelError(f"Cursor CLI returned invalid stream JSON: {exc}") from exc
            if not all(isinstance(event, Mapping) for event in events):
                raise PlannerModelError("Cursor CLI stream events must be JSON objects")
            init = next((
                event for event in events
                if event.get("type") == "system" and event.get("subtype") == "init"
            ), {})
            terminal = next((
                event for event in reversed(events) if event.get("type") == "result"
            ), None)
            if terminal is None:
                raise PlannerModelError("Cursor CLI stream is missing a terminal result event")
            record["session_id"] = terminal.get("session_id") or init.get("session_id")
            record["request_id"] = terminal.get("request_id")
            record["cli_duration_ms"] = terminal.get("duration_api_ms") or terminal.get("duration_ms")
            record["cli_usage"] = terminal.get("usage")
            record["response_model"] = init.get("model")
            record["api_key_source"] = init.get("apiKeySource")
            record["permission_mode"] = init.get("permissionMode")
            tool_events = [event for event in events if event.get("type") == "tool_call"]
            record["tool_event_count"] = len(tool_events)
            record["tool_call_names"] = sorted({
                name
                for event in tool_events
                if isinstance(event.get("tool_call"), Mapping)
                for name in event["tool_call"]
            })
            if tool_events:
                raise PlannerModelError(
                    "Cursor CLI attempted tool use despite the isolated no-tools configuration"
                )
            if terminal.get("is_error") or terminal.get("subtype") != "success":
                raise PlannerModelError(
                    f"Cursor CLI agent error: {_redact_secret(str(terminal.get('result', '')))}"
                )
            content = terminal.get("result")
            if not isinstance(content, str):
                raise PlannerModelError("Cursor CLI JSON envelope is missing a string result")
            secret = os.environ.get("CURSOR_API_KEY")
            if secret and secret in content:
                raise PlannerModelError("Cursor CLI response contained the API key; response discarded")
            record["raw_content"] = _redact_secret(content)
            payload, recovery = _extract_payload(content)
            if recovery:
                record["transport_recovery"] = recovery
            record["parsed_payload"] = payload
            raw_issues = self.validator.validate(payload, REASONER_SCHEMA_PATH)
            record["raw_schema_issues"] = [issue.as_dict() for issue in raw_issues]
            record["schema_issues"] = record["raw_schema_issues"]
            issues = raw_issues
            try:
                decision = ReasonerDecision.from_dict(payload)
                if self.state is not None and self.policy is not None:
                    self.formatter.format(decision, self.state, self.policy)
                    record["policy_valid"] = True
                else:
                    record["policy_valid"] = None
            except (TypeError, ValueError, KeyError, AttributeError) as exc:
                record["semantic_or_policy_error"] = f"{type(exc).__name__}: {exc}"
                record["policy_valid"] = False
            record["status"] = (
                "VALID" if not issues and record.get("policy_valid") is True else "INVALID"
            )
            return PlannerModelResult(
                payload=payload,
                response_id=(str(record["request_id"]) if record.get("request_id") else None),
                response_model=(str(record["response_model"]) if record.get("response_model") else None),
                usage=(record["cli_usage"] if isinstance(record.get("cli_usage"), Mapping) else None),
            )
        except subprocess.TimeoutExpired as exc:
            record["duration_seconds"] = round(time.monotonic() - started, 3)
            record["status"] = "ERROR"
            record["error"] = f"CursorCliTimeout: exceeded {self.timeout_seconds}s"
            raise PlannerModelError(record["error"], transient=True) from exc
        except Exception as exc:
            record.setdefault("duration_seconds", round(time.monotonic() - started, 3))
            record["status"] = "ERROR"
            record["error"] = _redact_secret(f"{type(exc).__name__}: {exc}")[:1500]
            raise
        finally:
            self.records.append(record)
            write_json(self.output, self.records)


def run_one(root: Path, model: str, case: str, seed: int) -> dict[str, Any]:
    _validate_models((model,))
    _validate_output_root(root)
    output = cursor_run_directory(root, model, case, seed)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing Cursor experiment: {output}")
    if not os.environ.get("CURSOR_API_KEY"):
        raise ValueError("CURSOR_API_KEY is required for the Cursor CLI Exp-6 runner")
    cli_binary = _resolve_cli()
    timeout_seconds = int(os.environ.get(
        "AMP_EXP6_CURSOR_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS),
    ))
    if timeout_seconds < 1:
        raise ValueError("AMP_EXP6_CURSOR_TIMEOUT_SECONDS must be positive")

    output.mkdir(mode=0o700, parents=True)
    os.environ.update({
        "AMP_PLANNER_MODEL": model,
        "AMP_GENERATION_MODEL": model,
        "AMP_PLANNER_SEED": str(seed),
    })
    source = ROOT / "single_agent" / "examples" / BENCHMARK_SOURCES[case]
    info = prepare(case, source, output / "initial-state.json", seed)
    client = CursorCliPlannerClient(
        model, output / "model-calls.json", cli_binary=cli_binary,
        timeout_seconds=timeout_seconds,
    )
    planner = AuditedHybridPlanner(
        LLMReasoner(client, config=LLMReasonerConfig(
            schema_hint=True, policy_hint=True, max_attempts=3,
        )),
        policy_controller=PolicyController(POLICY_CONFIG),
    )
    state = StateStore.load(output / "initial-state.json")
    report: dict[str, Any] = {
        "status": "STARTED",
        "transport": "cursor_cli_agent_ask",
        "model": model,
        "requested_model": model,
        "case": case,
        "seed": seed,
        "config": info,
        "cli_binary": Path(cli_binary).name,
        "cli_mode": "ask",
        "sampling_control": "Cursor CLI does not expose seed, temperature, or top_p controls",
        "sampling": {"experiment_seed": seed, "provider_seed": None,
                     "temperature": None, "top_p": None},
        "schema_hint": True,
        "policy_hint": True,
        "payload_normalization": "disabled",
        "max_planner_attempts": 3,
        "timeout_seconds": timeout_seconds,
        "candidate_target": 100,
        "max_steps": 50,
        "max_tool_calls": 150,
        "protocol": "full_budget_no_post_budget_fill_cursor_cli_ask",
        "planner_tools": "Cursor Ask mode; project tools and evaluation remain local",
    }
    write_json(output / "run-report.json", report)
    try:
        result = AgentExecutor().run(
            state, planner, max_steps=50, candidate_target=100,
            checkpoint_path=output / "final-state.json",
        )
        if not (output / "final-state.json").exists():
            StateStore.save(output / "final-state.json", result.state)
        report.update({
            "status": "COMPLETED",
            "step_count": len(result.steps),
            "stop_reason": (
                "CANDIDATE_TARGET_REACHED" if result.candidate_target_reached else
                planner.policy(result.state).terminal_reason if result.terminal else
                "PLANNER_STEP_LIMIT_REACHED"
            ),
            "final_state_fingerprint": result.state.fingerprint(),
        })
    except Exception as exc:
        report.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"[:1500]})
    finally:
        report["model_calls"] = len(client.records)
        report["invalid_or_error_calls"] = sum(
            item.get("status") != "VALID" for item in client.records
        )
        report["raw_schema_invalid_calls"] = sum(
            bool(item.get("raw_schema_issues")) for item in client.records
        )
        report["normalization_calls"] = sum(
            bool(item.get("normalization_changes")) for item in client.records
        )
        report["response_models"] = sorted({
            str(item["response_model"])
            for item in client.records if item.get("response_model")
        })
        report["cursor_cli_sessions"] = [
            item["session_id"] for item in client.records if item.get("session_id")
        ]
        write_json(output / "run-report.json", report)
    return report


def summarize(
    root: Path,
    *,
    models: tuple[str, ...],
    cases: tuple[str, ...] = DEFAULT_CASES,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    _validate_models(models)
    _validate_output_root(root)
    if output_dir is not None:
        _validate_output_root(output_dir)
    destination = output_dir or root / "analysis"
    result = summarize_benchmark(
        root, models=models, cases=cases, output_dir=destination,
    )
    result["transport"] = "cursor_cli_agent_ask"
    result["sampling_control"] = (
        "Cursor CLI does not expose seed, temperature, or top_p controls; the experiment seed "
        "is retained for state initialization only."
    )
    result["limitations"].extend((
        "This is a Cursor CLI Ask-mode agent comparison, not a direct raw-provider inference comparison.",
        "Cursor account model aliases and backend versions are not guaranteed to identify immutable weights.",
        "Provider-side sampling controls are unavailable through the Cursor CLI transport.",
    ))
    write_json(destination / "model_performance.json", result)
    return result


def _configured_models(raw: str | None) -> tuple[str, ...]:
    models = tuple(item.strip() for item in (raw or "").split(",") if item.strip())
    if not models:
        raise ValueError(
            "Set AMP_EXP6_CURSOR_MODELS to comma-separated model names accepted by your Cursor CLI"
        )
    _validate_models(models)
    return models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--case", choices=tuple(BENCHMARK_SOURCES), required=True)
    run_parser.add_argument("--model", required=True)
    run_parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    summary_parser = subparsers.add_parser("summarize")
    summary_parser.add_argument("--model", action="append")
    summary_parser.add_argument("--case", action="append", choices=tuple(BENCHMARK_SOURCES))
    summary_parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    if args.command == "run":
        result = run_one(args.output_root, args.model, args.case, args.seed)
        print(json.dumps({key: result.get(key) for key in (
            "model", "case", "seed", "status", "stop_reason", "model_calls", "error",
        )}, ensure_ascii=False), flush=True)
        if result["status"] != "COMPLETED":
            raise SystemExit(1)
        return

    models = tuple(args.model) if args.model else _configured_models(
        os.environ.get("AMP_EXP6_CURSOR_MODELS")
    )
    result = summarize(
        args.output_root, models=models, cases=tuple(args.case or DEFAULT_CASES),
        output_dir=args.output_dir,
    )
    print(json.dumps({key: result[key] for key in ("status", "completed", "required")}), flush=True)


if __name__ == "__main__":
    main()
