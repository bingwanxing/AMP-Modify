"""One-shot shared-filesystem relay for login-node-only model HTTP calls."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from generation.config import GenerationConfig
from generation.model_client import ModelCallError, ModelResult, OpenAIModelClient


PROTOCOL_VERSION = "1.0"


@dataclass(frozen=True)
class RelayPaths:
    root: Path

    @property
    def requests(self) -> Path:
        return self.root / "requests"

    @property
    def processing(self) -> Path:
        return self.root / "processing"

    @property
    def responses(self) -> Path:
        return self.root / "responses"

    @property
    def heartbeat(self) -> Path:
        return self.root / "heartbeat"

    @property
    def stop(self) -> Path:
        return self.root / "stop"

    def initialize(self) -> None:
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        for directory in (self.requests, self.processing, self.responses):
            directory.mkdir(mode=0o700, exist_ok=True)
            os.chmod(directory, 0o700)


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=True, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"relay message root must be an object: {path.name}")
    return value


class FilesystemRelayClient:
    """Model client used on compute nodes; it never opens a network connection."""

    def __init__(self, config: GenerationConfig, *, poll_interval: float = 0.05):
        config.validate()
        if config.transport != "filesystem" or not config.relay_dir:
            raise ValueError("FilesystemRelayClient requires filesystem transport and relay_dir")
        self.config = config
        self.paths = RelayPaths(Path(config.relay_dir).resolve())
        self.paths.initialize()
        self.poll_interval = poll_interval

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        schema_name: str,
    ) -> ModelResult:
        request_id = uuid.uuid4().hex
        request_path = self.paths.requests / f"{request_id}.json"
        response_path = self.paths.responses / f"{request_id}.json"
        _write_json_atomic(
            request_path,
            {
                "protocol_version": PROTOCOL_VERSION,
                "request_id": request_id,
                "model": self.config.model,
                "api_mode": self.config.api_mode,
                "timeout_seconds": self.config.timeout_seconds,
                "max_output_tokens": self.config.max_output_tokens,
                "reasoning_effort": self.config.reasoning_effort,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema": schema,
                "schema_name": schema_name,
            },
        )

        deadline = time.monotonic() + self.config.relay_timeout_seconds
        heartbeat_seen = False
        while time.monotonic() < deadline:
            if response_path.exists():
                response = _read_json(response_path)
                response_path.unlink(missing_ok=True)
                if response.get("protocol_version") != PROTOCOL_VERSION:
                    raise ModelCallError("relay protocol version mismatch", transient=False)
                if response.get("request_id") != request_id:
                    raise ModelCallError("relay response request_id mismatch", transient=False)
                if not response.get("ok"):
                    error = response.get("error", {})
                    raise ModelCallError(
                        str(error.get("message", "relay model call failed")),
                        transient=bool(error.get("transient", False)),
                        code=str(error.get("code", "MODEL_API_FAILED")),
                    )
                result = response["result"]
                return ModelResult(
                    payload=result["payload"],
                    response_id=result.get("response_id"),
                    response_model=result.get("response_model"),
                    usage=result.get("usage"),
                )
            if self.paths.heartbeat.exists():
                heartbeat_seen = True
                if time.time() - self.paths.heartbeat.stat().st_mtime > 15:
                    request_path.unlink(missing_ok=True)
                    raise ModelCallError("login-node relay heartbeat is stale", transient=True)
            elif heartbeat_seen:
                request_path.unlink(missing_ok=True)
                raise ModelCallError("login-node relay stopped", transient=True)
            time.sleep(self.poll_interval)

        request_path.unlink(missing_ok=True)
        raise ModelCallError(
            f"relay response timed out after {self.config.relay_timeout_seconds} seconds",
            transient=True,
        )


class RelayWorker:
    """Login-node worker that performs only model transport calls."""

    def __init__(
        self,
        queue_dir: Path,
        config: GenerationConfig,
        *,
        max_workers: int = 4,
        poll_interval: float = 0.05,
        client_factory: Callable[[GenerationConfig], Any] = OpenAIModelClient,
    ) -> None:
        if not config.api_key:
            raise ValueError("OPENAI_API_KEY must be set on the login node")
        self.paths = RelayPaths(queue_dir.resolve())
        self.paths.initialize()
        self.config = replace(config, transport="direct", relay_dir=None)
        self.max_workers = max_workers
        self.poll_interval = poll_interval
        self.client_factory = client_factory

    def serve(self) -> None:
        futures: dict[Future[None], Path] = {}
        last_heartbeat = 0.0
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            while True:
                now = time.monotonic()
                if now - last_heartbeat >= 1:
                    self.paths.heartbeat.touch(mode=0o600, exist_ok=True)
                    last_heartbeat = now

                for future in list(futures):
                    if not future.done():
                        continue
                    processing_path = futures.pop(future)
                    try:
                        future.result()
                    finally:
                        processing_path.unlink(missing_ok=True)

                available = self.max_workers - len(futures)
                if available:
                    for request_path in sorted(self.paths.requests.glob("*.json"))[:available]:
                        processing_path = self.paths.processing / request_path.name
                        try:
                            os.replace(request_path, processing_path)
                        except FileNotFoundError:
                            continue
                        futures[executor.submit(self._process, processing_path)] = processing_path

                pending_requests = any(self.paths.requests.glob("*.json"))
                if self.paths.stop.exists() and not futures and not pending_requests:
                    break
                time.sleep(self.poll_interval)
        self.paths.heartbeat.unlink(missing_ok=True)

    def _process(self, request_path: Path) -> None:
        request_id = request_path.stem
        response_path = self.paths.responses / f"{request_id}.json"
        try:
            request = _read_json(request_path)
            self._validate_request(request, request_id)
            call_config = replace(
                self.config,
                model=request["model"],
                api_mode=request["api_mode"],
                timeout_seconds=request["timeout_seconds"],
                max_output_tokens=request["max_output_tokens"],
                reasoning_effort=request["reasoning_effort"],
            )
            call_config.validate()
            result = self.client_factory(call_config).complete_json(
                system_prompt=request["system_prompt"],
                user_prompt=request["user_prompt"],
                schema=request["schema"],
                schema_name=request["schema_name"],
            )
            response = {
                "protocol_version": PROTOCOL_VERSION,
                "request_id": request_id,
                "ok": True,
                "result": {
                    "payload": result.payload,
                    "response_id": result.response_id,
                    "response_model": result.response_model,
                    "usage": result.usage,
                },
            }
        except ModelCallError as exc:
            response = {
                "protocol_version": PROTOCOL_VERSION,
                "request_id": request_id,
                "ok": False,
                "error": {
                    "code": exc.code,
                    "message": str(exc),
                    "transient": exc.transient,
                },
            }
        except Exception as exc:
            response = {
                "protocol_version": PROTOCOL_VERSION,
                "request_id": request_id,
                "ok": False,
                "error": {
                    "code": "MODEL_API_FAILED",
                    "message": f"relay error: {type(exc).__name__}: {exc}",
                    "transient": False,
                },
            }
        _write_json_atomic(response_path, response)

    @staticmethod
    def _validate_request(request: dict[str, Any], request_id: str) -> None:
        required = {
            "protocol_version",
            "request_id",
            "model",
            "api_mode",
            "timeout_seconds",
            "max_output_tokens",
            "reasoning_effort",
            "system_prompt",
            "user_prompt",
            "schema",
            "schema_name",
        }
        if set(request) != required:
            raise ValueError("relay request fields do not match protocol")
        if request["protocol_version"] != PROTOCOL_VERSION:
            raise ValueError("relay protocol version mismatch")
        if request["request_id"] != request_id:
            raise ValueError("relay request_id does not match filename")
        if request["api_mode"] not in {"chat_completions", "responses"}:
            raise ValueError("unsupported relay api_mode")
        if not isinstance(request["timeout_seconds"], int) or request["timeout_seconds"] < 1:
            raise ValueError("invalid relay timeout_seconds")
        if not isinstance(request["max_output_tokens"], int) or not 1 <= request["max_output_tokens"] <= 32768:
            raise ValueError("invalid relay max_output_tokens")
        for field in ("model", "system_prompt", "user_prompt", "schema_name"):
            if not isinstance(request[field], str) or not request[field]:
                raise ValueError(f"invalid relay field: {field}")
        if not isinstance(request["schema"], dict):
            raise ValueError("invalid relay schema")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve"])
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=4)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        RelayWorker(
            args.queue,
            GenerationConfig.from_env(),
            max_workers=args.max_workers,
        ).serve()
        return 0
    except (OSError, ValueError) as exc:
        print(f"relay failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
