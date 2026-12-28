"""Validate local Hugging Face assets before starting scientific inference."""

from __future__ import annotations

import json
from pathlib import Path


def _materialized(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("rb") as stream:
        return not stream.read(128).startswith(b"version https://git-lfs.github.com/spec/v1")


def validate_encoder_assets(path: Path, *, safetensors_only: bool = False) -> tuple[Path, ...]:
    if not _materialized(path / "config.json"):
        raise FileNotFoundError(f"Encoder config is missing: {path / 'config.json'}")
    if not any(_materialized(path / name) for name in ("tokenizer.json", "vocab.txt", "vocab.json")):
        raise FileNotFoundError(f"Encoder tokenizer is missing: {path}")
    names = ("model.safetensors",) if safetensors_only else ("model.safetensors", "pytorch_model.bin")
    for name in names:
        weight = path / name
        if _materialized(weight):
            return (weight,)
        index = path / f"{name}.index.json"
        if not index.is_file():
            continue
        document = json.loads(index.read_text(encoding="utf-8"))
        filenames = sorted(set(document.get("weight_map", {}).values()))
        shards = tuple(path / filename for filename in filenames)
        if any(path.resolve() not in shard.resolve().parents for shard in shards):
            raise ValueError(f"Encoder weight index contains an invalid shard path: {index}")
        if shards and all(_materialized(shard) for shard in shards):
            return shards
        raise FileNotFoundError(f"Encoder weight shards are missing or Git LFS pointers: {index}")
    raise FileNotFoundError(f"Encoder weights are missing or Git LFS pointers in {path}; run ./run_environment.sh encoders")
