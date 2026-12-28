"""Frozen ESM-2 and PeptideCLM-2 embedding adapters."""

from __future__ import annotations

import gc
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch


STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class ScreeningEntity:
    key: str
    display_sequence: str
    parent_sequence: str
    isomeric_smiles: str
    event_features: Mapping[str, Any]


def sanitize_chain(value: str) -> str:
    chars: list[str] = []
    for char in "".join(value.strip().split()).upper():
        if char in STANDARD_AA:
            chars.append(char)
        elif char.isalpha():
            chars.append("X")
    return "".join(chars)


def split_chains(value: str) -> list[str]:
    chains = [sanitize_chain(part) for part in value.split("|")]
    chains = [chain for chain in chains if chain]
    return chains if chains else ["X"]


def _masked_mean(
    hidden: torch.Tensor, attention_mask: torch.Tensor, special_tokens_mask: torch.Tensor
) -> torch.Tensor:
    mask = attention_mask.bool() & ~special_tokens_mask.bool()
    weights = mask.unsqueeze(-1).to(dtype=hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class FrozenEmbeddingEncoder:
    def __init__(
        self,
        *,
        esm_model_path: Path,
        peptideclm_model_path: Path,
        device: str = "",
        esm_batch_size: int = 8,
        smiles_batch_size: int = 16,
        max_smiles_length: int = 2048,
    ) -> None:
        self.esm_model_path = esm_model_path
        self.peptideclm_model_path = peptideclm_model_path
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.esm_batch_size = esm_batch_size
        self.smiles_batch_size = smiles_batch_size
        self.max_smiles_length = max_smiles_length

    def encode(self, entities: Sequence[ScreeningEntity]) -> tuple[np.ndarray, np.ndarray]:
        if not entities:
            raise ValueError("At least one screening entity is required")
        sequence = self._encode_sequences(entities)
        self._release_device_memory()
        smiles = self._encode_smiles([entity.isomeric_smiles for entity in entities])
        self._release_device_memory()
        return sequence, smiles

    @torch.inference_mode()
    def _encode_sequences(self, entities: Sequence[ScreeningEntity]) -> np.ndarray:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(self.esm_model_path), local_files_only=True
        )
        model = AutoModel.from_pretrained(
            str(self.esm_model_path),
            local_files_only=True,
            add_pooling_layer=False,
        ).eval().to(self.device)

        unique: "OrderedDict[str, None]" = OrderedDict()
        display_chains: list[list[str]] = []
        parent_chains: list[list[str]] = []
        for entity in entities:
            display = split_chains(entity.display_sequence)
            parent = split_chains(entity.parent_sequence)
            display_chains.append(display)
            parent_chains.append(parent)
            for chain in (*display, *parent):
                unique.setdefault(chain, None)

        chains = list(unique)
        pooled_by_chain: dict[str, np.ndarray] = {}
        for start in range(0, len(chains), self.esm_batch_size):
            batch = chains[start : start + self.esm_batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                add_special_tokens=True,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            special = inputs.pop("special_tokens_mask")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            amp_enabled = self.device.type == "cuda"
            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=amp_enabled
            ):
                hidden = model(**inputs).last_hidden_state
            pooled = _masked_mean(
                hidden.float(),
                inputs["attention_mask"],
                special.to(self.device),
            ).cpu().numpy().astype(np.float32)
            for chain, vector in zip(batch, pooled, strict=True):
                pooled_by_chain[chain] = vector

        embedding_dim = int(model.config.hidden_size)

        def pool(chains_for_entity: Sequence[str]) -> np.ndarray:
            weights = np.asarray([max(len(chain), 1) for chain in chains_for_entity])
            vectors = np.vstack([pooled_by_chain[chain] for chain in chains_for_entity])
            return np.average(vectors, axis=0, weights=weights).astype(np.float32)

        output = np.concatenate(
            (
                np.vstack([pool(chains_for_entity) for chains_for_entity in display_chains]),
                np.vstack([pool(chains_for_entity) for chains_for_entity in parent_chains]),
            ),
            axis=1,
        ).astype(np.float32)
        if output.shape[1] != embedding_dim * 2:
            raise ValueError("Unexpected ESM-2 embedding dimension")
        del model, tokenizer
        return output

    @torch.inference_mode()
    def _encode_smiles(self, smiles: Sequence[str]) -> np.ndarray:
        from transformers import AutoModel, AutoTokenizer

        from filtering.rotary import install_torchtune_rope_compat

        install_torchtune_rope_compat()

        tokenizer = AutoTokenizer.from_pretrained(
            str(self.peptideclm_model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
        model = AutoModel.from_pretrained(
            str(self.peptideclm_model_path),
            trust_remote_code=True,
            local_files_only=True,
            use_safetensors=True,
        ).eval().to(self.device)
        output = np.zeros((len(smiles), int(model.config.embed_dim)), dtype=np.float32)
        lengths: list[int] = []
        for start in range(0, len(smiles), 512):
            tokenized = tokenizer(
                list(smiles[start : start + 512]),
                add_special_tokens=True,
                truncation=False,
                return_length=True,
            )
            lengths.extend(int(value) for value in tokenized["length"])
        order = np.argsort(np.asarray(lengths, dtype=np.int32), kind="stable")

        for start in range(0, len(order), self.smiles_batch_size):
            indices = order[start : start + self.smiles_batch_size]
            batch = [smiles[int(index)] for index in indices]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_smiles_length,
                return_tensors="pt",
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            model_output = model(**inputs)
            pooled = (
                model_output.get("mean_pool")
                if isinstance(model_output, Mapping)
                else getattr(model_output, "mean_pool", None)
            )
            if pooled is None:
                special = torch.zeros_like(inputs["attention_mask"])
                hidden = (
                    model_output.get("last_layer")
                    if isinstance(model_output, Mapping)
                    else model_output.last_hidden_state
                )
                pooled = _masked_mean(
                    hidden,
                    inputs["attention_mask"],
                    special,
                )
            output[indices] = pooled.detach().float().cpu().numpy()
        if not np.isfinite(output).all():
            raise ValueError("PeptideCLM-2 produced non-finite embeddings")
        del model, tokenizer
        return output

    def _release_device_memory(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
