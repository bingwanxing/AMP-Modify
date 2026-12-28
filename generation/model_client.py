"""OpenAI-compatible adapters for schema-constrained JSON generation."""

from __future__ import annotations

import copy
import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from generation.config import GenerationConfig
from generation.endpoints import api_base_url, api_endpoint_url
from generation.validator import load_json


@dataclass(frozen=True)
class ModelResult:
    payload: dict[str, Any]
    response_id: str | None
    response_model: str | None
    usage: dict[str, Any] | None


class ModelCallError(RuntimeError):
    def __init__(self, message: str, *, transient: bool, code: str = "MODEL_API_FAILED"):
        super().__init__(message)
        self.transient = transient
        self.code = code


def _json_pointer(document: Any, fragment: str) -> Any:
    if not fragment:
        return document
    if not fragment.startswith("/"):
        raise ValueError(f"unsupported JSON pointer: #{fragment}")
    value = document
    for token in fragment[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        value = value[token]
    return value


def inline_schema_refs(schema_path: Path) -> dict[str, Any]:
    """Return a self-contained copy of a local JSON Schema."""

    cache: dict[Path, Any] = {}

    def read(path: Path) -> Any:
        path = path.resolve()
        if path not in cache:
            cache[path] = load_json(path)
        return cache[path]

    def expand(value: Any, current_path: Path, stack: tuple[tuple[Path, str], ...]) -> Any:
        if isinstance(value, list):
            return [expand(item, current_path, stack) for item in value]
        if not isinstance(value, dict):
            return copy.deepcopy(value)
        if "$ref" in value:
            ref = value["$ref"]
            file_part, _, fragment = ref.partition("#")
            target_path = (current_path.parent / file_part).resolve() if file_part else current_path
            marker = (target_path, fragment)
            if marker in stack:
                raise ValueError(f"cyclic schema reference: {ref}")
            target = _json_pointer(read(target_path), fragment)
            expanded = expand(target, target_path, (*stack, marker))
            siblings = {key: item for key, item in value.items() if key != "$ref"}
            if siblings:
                return {"allOf": [expanded, expand(siblings, current_path, stack)]}
            return expanded
        return {
            key: expand(item, current_path, stack)
            for key, item in value.items()
            if key != "$schema"
        }

    expanded = expand(read(schema_path.resolve()), schema_path.resolve(), ())
    if not isinstance(expanded, dict):
        raise ValueError("root JSON Schema must be an object")
    return expanded


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    raise TypeError(f"unsupported JSON value type: {type(value).__name__}")


def make_structured_output_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Adapt a canonical schema to the Structured Outputs JSON Schema subset.

    The returned value is a deep copy. Canonical schemas remain unchanged for local
    validation, including constraints that the API subset cannot express.
    """

    def convert(value: Any) -> Any:
        if isinstance(value, list):
            return [convert(item) for item in value]
        if not isinstance(value, dict):
            return copy.deepcopy(value)

        converted: dict[str, Any] = {}
        const_present = "const" in value
        for key, item in value.items():
            if key in {"$schema", "uniqueItems", "const"}:
                continue
            output_key = "anyOf" if key == "oneOf" else key
            converted[output_key] = convert(item)

        if const_present:
            const_value = copy.deepcopy(value["const"])
            converted["enum"] = [const_value]
            converted.setdefault("type", _json_type(const_value))
        elif "enum" in converted and "type" not in converted:
            enum_types = {_json_type(item) for item in converted["enum"]}
            if len(enum_types) == 1:
                converted["type"] = enum_types.pop()
            elif len(enum_types) == 2 and "null" in enum_types:
                non_null_type = next(item for item in enum_types if item != "null")
                converted["type"] = [non_null_type, "null"]

        return converted

    return convert(schema)


def load_structured_output_schema(schema_path: Path) -> dict[str, Any]:
    """Load, inline, and adapt a local schema for a model API request."""

    return make_structured_output_schema(inline_schema_refs(schema_path))


class OpenAIModelClient:
    def __init__(self, config: GenerationConfig):
        config.validate()
        if not config.api_key:
            raise ValueError("OPENAI_API_KEY is required for model calls")
        try:
            from openai import OpenAI
        except ImportError:
            self._client = None
        else:
            client_args: dict[str, Any] = {
                "api_key": config.api_key,
                "timeout": config.timeout_seconds,
                "max_retries": 0,
            }
            if config.base_url:
                client_args["base_url"] = api_base_url(config.base_url)
            self._client = OpenAI(**client_args)
        self.config = config

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        schema_name: str,
    ) -> ModelResult:
        try:
            if self._client is None:
                response = self._raw_http_call(
                    system_prompt, user_prompt, schema, schema_name
                )
                content, refusal = self._raw_content(response)
                if refusal:
                    raise ModelCallError(
                        refusal, transient=False, code="MODEL_REFUSAL"
                    )
            elif self.config.api_mode == "responses":
                response = self._responses_call(system_prompt, user_prompt, schema, schema_name)
                content = getattr(response, "output_text", None)
            else:
                response = self._chat_call(system_prompt, user_prompt, schema, schema_name)
                message = response.choices[0].message
                refusal = getattr(message, "refusal", None)
                if refusal:
                    raise ModelCallError(str(refusal), transient=False, code="MODEL_REFUSAL")
                content = self._chat_content(message.content)
        except ModelCallError:
            raise
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            transient = status_code == 429 or (isinstance(status_code, int) and status_code >= 500)
            transient = transient or type(exc).__name__ in {
                "APITimeoutError",
                "APIConnectionError",
                "RateLimitError",
                "InternalServerError",
            }
            raise ModelCallError(
                f"{type(exc).__name__}: {exc}", transient=transient
            ) from exc

        if not content:
            raise ModelCallError(
                "model returned no JSON content", transient=False, code="MODEL_RESPONSE_INVALID"
            )
        try:
            payload = json.loads(content)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ModelCallError(
                f"model returned invalid JSON: {exc}",
                transient=False,
                code="MODEL_RESPONSE_INVALID",
            ) from exc
        if not isinstance(payload, dict):
            raise ModelCallError(
                "model response root must be an object",
                transient=False,
                code="MODEL_RESPONSE_INVALID",
            )
        usage = self._field(response, "usage")
        return ModelResult(
            payload=payload,
            response_id=self._field(response, "id"),
            response_model=self._field(response, "model"),
            usage=self._to_dict(usage),
        )

    def _raw_http_call(
        self, system_prompt: str, user_prompt: str, schema: dict[str, Any], schema_name: str
    ) -> dict[str, Any]:
        if self.config.api_mode == "responses":
            path = "responses"
            payload: dict[str, Any] = {
                "model": self.config.model,
                "instructions": system_prompt,
                "input": user_prompt,
                "max_output_tokens": self.config.max_output_tokens,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "strict": True,
                        "schema": schema,
                    }
                },
            }
            if self.config.reasoning_effort:
                payload["reasoning"] = {"effort": self.config.reasoning_effort}
            if self.config.seed is not None:
                payload["seed"] = self.config.seed
            if self.config.temperature is not None:
                payload["temperature"] = self.config.temperature
            if self.config.top_p is not None:
                payload["top_p"] = self.config.top_p
        else:
            path = "chat/completions"
            payload = {
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_completion_tokens": self.config.max_output_tokens,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": schema,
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

        request = urllib.request.Request(
            api_endpoint_url(self.config.base_url, path),
            data=json.dumps(payload, ensure_ascii=True).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as handle:
                body = handle.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:1000]
            raise ModelCallError(
                f"HTTP {exc.code}: {body}",
                transient=exc.code == 429 or exc.code >= 500,
            ) from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
            raise ModelCallError(f"{type(exc).__name__}: {exc}", transient=True) from exc
        try:
            response = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ModelCallError(
                f"API returned invalid JSON: {exc}",
                transient=False,
                code="MODEL_RESPONSE_INVALID",
            ) from exc
        if not isinstance(response, dict):
            raise ModelCallError(
                "API response root must be an object",
                transient=False,
                code="MODEL_RESPONSE_INVALID",
            )
        return response

    def _raw_content(self, response: dict[str, Any]) -> tuple[str | None, str | None]:
        if self.config.api_mode == "chat_completions":
            try:
                message = response["choices"][0]["message"]
            except (KeyError, IndexError, TypeError) as exc:
                raise ModelCallError(
                    "Chat Completions response has no assistant message",
                    transient=False,
                    code="MODEL_RESPONSE_INVALID",
                ) from exc
            return self._chat_content(message.get("content")), message.get("refusal")

        if isinstance(response.get("output_text"), str):
            return response["output_text"], None
        pieces: list[str] = []
        refusals: list[str] = []
        for output in response.get("output", []):
            for content in output.get("content", []):
                if content.get("type") == "output_text" and isinstance(content.get("text"), str):
                    pieces.append(content["text"])
                if content.get("type") == "refusal" and isinstance(content.get("refusal"), str):
                    refusals.append(content["refusal"])
        return "".join(pieces) or None, "; ".join(refusals) or None

    def _responses_call(
        self, system_prompt: str, user_prompt: str, schema: dict[str, Any], schema_name: str
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "instructions": system_prompt,
            "input": user_prompt,
            "max_output_tokens": self.config.max_output_tokens,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                }
            },
        }
        if self.config.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.config.reasoning_effort}
        if self.config.seed is not None:
            kwargs["seed"] = self.config.seed
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        if self.config.top_p is not None:
            kwargs["top_p"] = self.config.top_p
        return self._client.responses.create(**kwargs)

    def _chat_call(
        self, system_prompt: str, user_prompt: str, schema: dict[str, Any], schema_name: str
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_completion_tokens": self.config.max_output_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        if self.config.reasoning_effort:
            kwargs["reasoning_effort"] = self.config.reasoning_effort
        if self.config.seed is not None:
            kwargs["seed"] = self.config.seed
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        if self.config.top_p is not None:
            kwargs["top_p"] = self.config.top_p
        return self._client.chat.completions.create(**kwargs)

    @staticmethod
    def _chat_content(content: Any) -> str | None:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            pieces: list[str] = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    pieces.append(part["text"])
                elif isinstance(getattr(part, "text", None), str):
                    pieces.append(part.text)
            return "".join(pieces) or None
        return None

    @staticmethod
    def _field(value: Any, name: str) -> Any:
        if isinstance(value, dict):
            return value.get(name)
        return getattr(value, name, None)

    @staticmethod
    def _to_dict(value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        if hasattr(value, "model_dump"):
            return value.model_dump()
        if isinstance(value, dict):
            return value
        return None
