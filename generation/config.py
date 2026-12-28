"""Runtime configuration for the instruction-generation pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass


API_MODES = {"chat_completions", "responses"}
STAGE1_MODES = {"deterministic", "llm"}
TRANSPORTS = {"direct", "filesystem"}


def _positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = int(raw)
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class GenerationConfig:
    model: str = "gpt-5.6-sol"
    api_mode: str = "chat_completions"
    stage1_mode: str = "deterministic"
    transport: str = "direct"
    api_key: str | None = None
    base_url: str | None = None
    timeout_seconds: int = 120
    max_output_tokens: int = 4096
    reasoning_effort: str | None = None
    relay_dir: str | None = None
    relay_timeout_seconds: int = 180
    knowledge_database: str | None = None
    knowledge_required: bool = False
    seed: int | None = None
    temperature: float | None = None
    top_p: float | None = None

    @classmethod
    def from_env(cls) -> "GenerationConfig":
        config = cls(
            model=os.environ.get("AMP_GENERATION_MODEL", "gpt-5.6-sol"),
            api_mode=os.environ.get("AMP_GENERATION_API_MODE", "chat_completions"),
            stage1_mode=os.environ.get("AMP_GENERATION_STAGE1_MODE", "deterministic"),
            transport=os.environ.get("AMP_GENERATION_TRANSPORT", "direct"),
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_BASE_URL"),
            timeout_seconds=_positive_int("AMP_GENERATION_TIMEOUT_SECONDS", 120),
            max_output_tokens=_positive_int("AMP_GENERATION_MAX_OUTPUT_TOKENS", 4096),
            reasoning_effort=os.environ.get("AMP_GENERATION_REASONING_EFFORT") or None,
            relay_dir=os.environ.get("AMP_GENERATION_RELAY_DIR") or None,
            relay_timeout_seconds=_positive_int("AMP_GENERATION_RELAY_TIMEOUT_SECONDS", 180),
            knowledge_database=os.environ.get("AMP_KNOWLEDGE_DATABASE") or None,
            knowledge_required=_boolean("AMP_KNOWLEDGE_REQUIRED"),
            seed=_optional_int("AMP_GENERATION_SEED"),
            temperature=_optional_float("AMP_GENERATION_TEMPERATURE"),
            top_p=_optional_float("AMP_GENERATION_TOP_P"),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.api_mode not in API_MODES:
            raise ValueError(f"api_mode must be one of {sorted(API_MODES)}")
        if self.stage1_mode not in STAGE1_MODES:
            raise ValueError(f"stage1_mode must be one of {sorted(STAGE1_MODES)}")
        if self.transport not in TRANSPORTS:
            raise ValueError(f"transport must be one of {sorted(TRANSPORTS)}")
        if self.transport == "filesystem" and not self.relay_dir:
            raise ValueError("AMP_GENERATION_RELAY_DIR is required for filesystem transport")
        if not self.model:
            raise ValueError("model must not be empty")
        if self.knowledge_required and not self.knowledge_database:
            raise ValueError("AMP_KNOWLEDGE_DATABASE is required when knowledge is required")



def _boolean(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


def _optional_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    return int(raw)


def _optional_float(name: str) -> float | None:
    raw = os.environ.get(name)
    return float(raw) if raw is not None else None
