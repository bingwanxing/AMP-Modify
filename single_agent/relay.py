"""One-shot filesystem relay owned by single_agent for planner model calls."""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

from single_agent.model_client import (
    DirectPlannerModelClient,
    PlannerModelConfig,
    PlannerModelError,
    _ensure_queue,
    _read_json,
    _write_json,
)


class PlannerRelay:
    def __init__(self, queue: Path, config: PlannerModelConfig) -> None:
        if not config.api_key:
            raise ValueError("OPENAI_API_KEY must be set for the login-node relay")
        self.queue = queue.resolve()
        _ensure_queue(self.queue)
        self.config = replace(config, transport="direct", relay_dir=None)

    def serve(self) -> None:
        while True:
            for request_path in sorted((self.queue / "requests").glob("*.json")):
                processing = self.queue / "processing" / request_path.name
                try:
                    os.replace(request_path, processing)
                except FileNotFoundError:
                    continue
                self._process(processing)
                processing.unlink(missing_ok=True)
            if (self.queue / "stop").exists() and not any((self.queue / "requests").glob("*.json")):
                return
            time.sleep(0.05)

    def _process(self, request_path: Path) -> None:
        request_id = request_path.stem
        try:
            request = _read_json(request_path)
            if request.get("version") != "1.0" or request.get("request_id") != request_id:
                raise PlannerModelError("invalid planner relay request")
            config = replace(
                self.config,
                model=str(request["model"]),
                timeout_seconds=int(request["timeout_seconds"]),
                max_output_tokens=int(request["max_output_tokens"]),
                reasoning_effort=request.get("reasoning_effort"),
            )
            result = DirectPlannerModelClient(config).complete_json(
                system_prompt=str(request["system_prompt"]),
                user_prompt=str(request["user_prompt"]),
                schema=dict(request["schema"]),
                schema_name=str(request["schema_name"]),
            )
            response: Mapping[str, Any] = {
                "request_id": request_id,
                "ok": True,
                "result": {
                    "payload": result.payload,
                    "response_id": result.response_id,
                    "response_model": result.response_model,
                    "usage": result.usage,
                },
            }
        except PlannerModelError as exc:
            response = {
                "request_id": request_id,
                "ok": False,
                "error": {"message": str(exc), "transient": exc.transient},
            }
        except Exception as exc:
            response = {
                "request_id": request_id,
                "ok": False,
                "error": {"message": f"relay request failed: {type(exc).__name__}: {exc}", "transient": False},
            }
        _write_json(self.queue / "responses" / f"{request_id}.json", response)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m single_agent.relay")
    subparsers = parser.add_subparsers(dest="command", required=True)
    serve = subparsers.add_parser("serve")
    serve.add_argument("--queue", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "serve":
        PlannerRelay(args.queue, PlannerModelConfig.from_env()).serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
