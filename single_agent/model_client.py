"""Minimal OpenAI-compatible structured-output transport owned by single_agent."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from generation.endpoints import api_endpoint_url


class PlannerModelError(RuntimeError):
    """A model or relay transport failure with retry classification."""

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


@dataclass(frozen=True, slots=True)
class PlannerModelResult:
    payload: Mapping[str, Any]
    response_id: str | None = None
    response_model: str | None = None
    usage: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PlannerModelConfig:
    model: str = "gpt-5.6-sol"
    transport: str = "direct"
    api_key: str | None = None
    base_url: str | None = None
    timeout_seconds: int = 120
    max_output_tokens: int = 4096
    reasoning_effort: str | None = None
    relay_dir: str | None = None
    relay_timeout_seconds: int = 180
    seed: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    schema_strict: bool = False
    enable_thinking: bool | None = None
    stream: bool = False

    @classmethod
    def from_env(cls) -> "PlannerModelConfig":
        return cls(
            model=os.environ.get("AMP_PLANNER_MODEL", "gpt-5.6-sol"),
            transport=os.environ.get("AMP_PLANNER_TRANSPORT", "direct"),
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_BASE_URL"),
            timeout_seconds=_positive_int("AMP_PLANNER_TIMEOUT_SECONDS", 120),
            max_output_tokens=_positive_int("AMP_PLANNER_MAX_OUTPUT_TOKENS", 4096),
            reasoning_effort=os.environ.get("AMP_PLANNER_REASONING_EFFORT") or None,
            relay_dir=os.environ.get("AMP_PLANNER_RELAY_DIR") or None,
            relay_timeout_seconds=_positive_int("AMP_PLANNER_RELAY_TIMEOUT_SECONDS", 180),
            seed=_optional_int("AMP_PLANNER_SEED"),
            temperature=_optional_float("AMP_PLANNER_TEMPERATURE"),
            top_p=_optional_float("AMP_PLANNER_TOP_P"),
            schema_strict=_optional_bool("AMP_PLANNER_SCHEMA_STRICT", False),
            enable_thinking=_optional_bool("AMP_PLANNER_ENABLE_THINKING", None),
            stream=_optional_bool("AMP_PLANNER_STREAM", False) is True,
        )

    def validate(self) -> None:
        if not self.model.strip():
            raise ValueError("AMP_PLANNER_MODEL must be non-empty")
        if self.transport not in {"direct", "filesystem"}:
            raise ValueError("AMP_PLANNER_TRANSPORT must be 'direct' or 'filesystem'")
        if self.transport != "direct" and (
            self.schema_strict or self.enable_thinking is not None or self.stream
        ):
            raise ValueError(
                "schema_strict, enable_thinking, and stream require direct planner transport"
            )
        if self.transport == "filesystem" and not self.relay_dir:
            raise ValueError("AMP_PLANNER_RELAY_DIR is required for filesystem transport")
        if self.timeout_seconds < 1 or self.max_output_tokens < 1 or self.relay_timeout_seconds < 1:
            raise ValueError("planner model timeout and output limits must be positive")


class DirectPlannerModelClient:
    """Chat Completions client using only the Python standard library."""

    def __init__(self, config: PlannerModelConfig) -> None:
        config.validate()
        if config.transport != "direct":
            raise ValueError("DirectPlannerModelClient requires direct transport")
        if not config.api_key:
            raise ValueError("OPENAI_API_KEY is required for direct planner transport")
        self.config = config

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        schema_name: str,
    ) -> PlannerModelResult:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": self.config.max_output_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name, "schema": schema, "strict": self.config.schema_strict,
                },
            },
        }
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort
        if self.config.seed is not None:
            payload["seed"] = self.config.seed
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        if self.config.top_p is not None:
            payload["top_p"] = self.config.top_p
        if self.config.enable_thinking is not None:
            payload["enable_thinking"] = self.config.enable_thinking
        if self.config.stream:
            payload["stream"] = True
        request = urllib.request.Request(
            _chat_url(self.config.base_url),
            data=json.dumps(payload, ensure_ascii=True).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise PlannerModelError(
                f"planner HTTP {exc.code}: {detail}", transient=exc.code >= 500 or exc.code == 429
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise PlannerModelError(f"planner transport failed: {exc}", transient=True) from exc
        if self.config.stream:
            raw, _ = decode_sse_response(body)
        else:
            try:
                raw = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise PlannerModelError(f"planner response is not valid JSON: {exc}") from exc
        try:
            content = raw["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            if not isinstance(parsed, Mapping):
                raise TypeError("structured response root is not an object")
            return PlannerModelResult(
                payload=dict(parsed),
                response_id=raw.get("id"),
                response_model=raw.get("model"),
                usage=(dict(raw["usage"]) if isinstance(raw.get("usage"), Mapping) else None),
            )
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise PlannerModelError(f"planner response is not valid structured JSON: {exc}") from exc


def decode_sse_response(body: bytes) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate an OpenAI-compatible chat-completion SSE response."""
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PlannerModelError(f"planner SSE response is not UTF-8: {exc}") from exc
    content: list[str] = []
    response_id = None
    response_model = None
    usage = None
    finish_reason = None
    event_count = 0
    reasoning_chars = 0
    done = False
    data_lines: list[str] = []

    def consume_event() -> None:
        nonlocal response_id, response_model, usage, finish_reason
        nonlocal event_count, reasoning_chars, done
        if not data_lines:
            return
        event_data = "\n".join(data_lines)
        data_lines.clear()
        if event_data.strip() == "[DONE]":
            done = True
            return
        try:
            event = json.loads(event_data)
        except json.JSONDecodeError as exc:
            raise PlannerModelError(f"planner SSE event is not valid JSON: {exc}") from exc
        if not isinstance(event, Mapping):
            raise PlannerModelError("planner SSE event root must be an object")
        if event.get("error"):
            raise PlannerModelError(f"planner SSE error: {str(event['error'])[:1000]}")
        event_count += 1
        response_id = event.get("id") or response_id
        response_model = event.get("model") or response_model
        if isinstance(event.get("usage"), Mapping):
            usage = dict(event["usage"])
        choices = event.get("choices") or []
        if not isinstance(choices, list):
            raise PlannerModelError("planner SSE choices must be an array")
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            finish_reason = choice.get("finish_reason") or finish_reason
            delta = choice.get("delta") or {}
            if not isinstance(delta, Mapping):
                continue
            piece = delta.get("content")
            if isinstance(piece, str):
                content.append(piece)
            reasoning = delta.get("reasoning_content")
            if isinstance(reasoning, str):
                reasoning_chars += len(reasoning)

    for line in text.splitlines():
        if not line:
            consume_event()
        elif line.startswith(":"):
            continue
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    consume_event()
    if not done:
        raise PlannerModelError("planner SSE stream ended before [DONE]", transient=True)
    content_text = "".join(content)
    if not content_text:
        raise PlannerModelError("planner SSE stream contained no assistant content")
    result: dict[str, Any] = {
        "id": response_id,
        "model": response_model,
        "choices": [{
            "message": {"content": content_text},
            "finish_reason": finish_reason,
        }],
    }
    if usage is not None:
        result["usage"] = usage
    return result, {
        "event_count": event_count,
        "content_chars": len(content_text),
        "reasoning_chars": reasoning_chars,
        "done": done,
    }


class FilesystemPlannerModelClient:
    """Compute-node client that delegates HTTPS calls to a login-node relay."""

    def __init__(self, config: PlannerModelConfig) -> None:
        config.validate()
        if config.transport != "filesystem" or not config.relay_dir:
            raise ValueError("FilesystemPlannerModelClient requires filesystem transport and relay_dir")
        self.config = config
        self.queue = Path(config.relay_dir).resolve()
        _ensure_queue(self.queue)

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        schema_name: str,
    ) -> PlannerModelResult:
        request_id = uuid.uuid4().hex
        response_path = self.queue / "responses" / f"{request_id}.json"
        _write_json(
            self.queue / "requests" / f"{request_id}.json",
            {
                "version": "1.0",
                "request_id": request_id,
                "model": self.config.model,
                "timeout_seconds": self.config.timeout_seconds,
                "max_output_tokens": self.config.max_output_tokens,
                "reasoning_effort": self.config.reasoning_effort,
                "seed": self.config.seed,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema": schema,
                "schema_name": schema_name,
            },
        )
        deadline = time.monotonic() + self.config.relay_timeout_seconds
        while time.monotonic() < deadline:
            if response_path.is_file():
                response = _read_json(response_path)
                response_path.unlink(missing_ok=True)
                if response.get("request_id") != request_id:
                    raise PlannerModelError("planner relay returned a mismatched request ID")
                if not response.get("ok"):
                    error = response.get("error", {})
                    raise PlannerModelError(
                        str(error.get("message", "planner relay failed")),
                        transient=bool(error.get("transient", False)),
                    )
                result = response.get("result")
                if not isinstance(result, Mapping) or not isinstance(result.get("payload"), Mapping):
                    raise PlannerModelError("planner relay returned an invalid payload")
                return PlannerModelResult(
                    payload=dict(result["payload"]),
                    response_id=result.get("response_id"),
                    response_model=result.get("response_model"),
                    usage=(
                        dict(result["usage"])
                        if isinstance(result.get("usage"), Mapping)
                        else None
                    ),
                )
            time.sleep(0.05)
        raise PlannerModelError("planner relay response timed out", transient=True)


def create_planner_model_client(config: PlannerModelConfig):
    config.validate()
    if config.transport == "filesystem":
        return FilesystemPlannerModelClient(config)
    return DirectPlannerModelClient(config)


def load_local_schema(path: Path) -> dict[str, Any]:
    """Load a local JSON Schema and inline local/external file references."""
    cache: dict[Path, Any] = {}

    def document(source: Path) -> Any:
        source = source.resolve()
        if source not in cache:
            cache[source] = json.loads(source.read_text(encoding="utf-8"))
        return cache[source]

    def pointer(value: Any, fragment: str) -> Any:
        current = value
        for token in fragment.lstrip("#/").split("/") if fragment else ():
            current = current[token.replace("~1", "/").replace("~0", "~")]
        return current

    def resolve(value: Any, source: Path) -> Any:
        if isinstance(value, list):
            return [resolve(item, source) for item in value]
        if not isinstance(value, Mapping):
            return value
        if "$ref" in value and isinstance(value["$ref"], str):
            reference = value["$ref"]
            file_name, marker, fragment = reference.partition("#")
            target_source = (source.parent / file_name).resolve() if file_name else source
            target = pointer(document(target_source), f"#{fragment}" if marker else "")
            resolved = resolve(target, target_source)
            siblings = {key: item for key, item in value.items() if key != "$ref"}
            return {**resolved, **resolve(siblings, source)} if siblings else resolved
        return {key: resolve(item, source) for key, item in value.items()}

    return resolve(document(path), path.resolve())


def _chat_url(base_url: str | None) -> str:
    return api_endpoint_url(base_url, "chat/completions")


def _positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = int(raw)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _ensure_queue(queue: Path) -> None:
    for path in (queue, queue / "requests", queue / "responses", queue / "processing"):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(path, 0o700)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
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
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PlannerModelError("planner relay message root must be an object")
    return value


def _optional_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    return int(raw)


def _optional_float(name: str) -> float | None:
    raw = os.environ.get(name)
    return float(raw) if raw is not None else None


def _optional_bool(name: str, default: bool | None) -> bool | None:
    raw = os.environ.get(name)
    if raw is None:
        return default
    if raw.strip().lower() in {"1", "true", "yes", "on"}:
        return True
    if raw.strip().lower() in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")
