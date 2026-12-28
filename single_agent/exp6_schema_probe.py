"""Run one non-scored, single-decision schema probe for a Qwen Planner."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from single_agent.exp6_benchmark import BENCHMARK_SOURCES, POLICY_CONFIG
from single_agent.exp6_pilot import AuditedPlannerClient, ROOT, write_json
from single_agent.hybrid import HybridPlanner
from single_agent.model_client import PlannerModelConfig
from single_agent.policy import PolicyController
from single_agent.reasoner import LLMReasoner, LLMReasonerConfig
from single_agent.reviewer_repro_setup import prepare
from single_agent.state import StateStore


MODELS = ("Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B")
DEFAULT_OUTPUT_ROOT = ROOT / "outputs/model_comparison/qwen35_schema_probe_20261112_alias_norm_v1"


def run_probe(
    model: str,
    output_root: Path,
    *,
    stage: str,
    state_source: Path | None = None,
    max_attempts: int = 3,
) -> dict[str, Any]:
    output = output_root / f"C2_seed42_{stage}_{model.replace('/', '_')}"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite schema probe: {output}")
    output.mkdir(mode=0o700, parents=True)

    os.environ.update({
        "AMP_PLANNER_MODEL": model,
        "AMP_PLANNER_SEED": "42",
        "AMP_PLANNER_TEMPERATURE": "1.0",
        "AMP_PLANNER_TOP_P": "1.0",
    })
    source = ROOT / "single_agent/examples" / BENCHMARK_SOURCES["C2"]
    if state_source is None:
        prepare("C2", source, output / "initial-state.json", 42)
    else:
        state = StateStore.load(state_source)
        if state.task.source_sequence != StateStore.load(source).task.source_sequence:
            raise ValueError("probe state does not belong to C2")
        if state.candidates.candidates:
            raise ValueError("probe state must not contain generated candidates")
        if state.hypotheses or not state.evidence.baseline_features or not state.evidence.knowledge_evidence:
            raise ValueError("probe state must require creating a hypothesis from retrieved evidence")
        StateStore.save(output / "initial-state.json", state)
    state = StateStore.load(output / "initial-state.json")

    config = replace(
        PlannerModelConfig.from_env(),
        timeout_seconds=120,
        schema_strict=True,
        enable_thinking=False,
    )
    if config.transport != "direct" or not config.api_key:
        raise ValueError("schema probe requires direct transport and an API key")

    client = AuditedPlannerClient(
        config, output / "model-calls.json", normalize_payload_aliases=True,
    )
    planner = HybridPlanner(
        LLMReasoner(client, config=LLMReasonerConfig(
            schema_hint=True,
            policy_hint=True,
            max_attempts=max_attempts,
        )),
        policy_controller=PolicyController(POLICY_CONFIG),
    )
    client.state = state
    client.policy = planner.policy(state)

    report: dict[str, Any] = {
        "status": "STARTED",
        "model": model,
        "case": "C2",
        "seed": 42,
        "stage": stage,
        "initial_state_fingerprint": state.fingerprint(),
        "temperature": config.temperature,
        "top_p": config.top_p,
        "schema_strict": config.schema_strict,
        "normalize_payload_aliases": True,
        "enable_thinking": config.enable_thinking,
        "max_attempts": max_attempts,
        "tools_executed": False,
        "scored": False,
    }
    write_json(output / "probe-report.json", report)
    try:
        decision = planner.plan(state)
        report.update({"status": "VALID", "action": decision.action.value})
    except Exception as exc:
        report.update({"status": "INVALID", "error": f"{type(exc).__name__}: {exc}"[:1500]})
    finally:
        record = client.records[-1] if client.records else {}
        report.update({
            "api_calls": len(client.records),
            "schema_valid": not record.get("schema_issues") if record else None,
            "schema_issues": record.get("schema_issues", []),
            "policy_valid": record.get("policy_valid"),
            "response_model": record.get("response_model"),
            "response_id": record.get("response_id"),
        })
        write_json(output / "probe-report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--stage", default="initial")
    parser.add_argument("--state-source", type=Path)
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args()
    report = run_probe(
        args.model, args.output_root, stage=args.stage, state_source=args.state_source,
        max_attempts=args.max_attempts,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
