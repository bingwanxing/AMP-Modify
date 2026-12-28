"""Inference-only compatibility model for the frozen amp filter checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from filtering.config import DIRECTION_LABELS, MAIN_HEADS


class MLPEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


class AmpOrdinalBase(nn.Module):
    """Minimal frozen-inference reconstruction of the omitted v2 base class."""

    def __init__(
        self,
        *,
        sequence_input_dim: int,
        smiles_input_dim: int,
        event_dim: int,
        args: SimpleNamespace,
    ) -> None:
        super().__init__()
        self.use_sequence_branch = not args.disable_sequence_branch
        self.use_smiles_branch = not args.disable_smiles_branch
        self.use_event_branch = not args.disable_event_branch
        self.sequence_mode = "precomputed"
        self.smiles_mode = "precomputed"
        self.branch_output_dim = int(args.branch_output_dim)
        self.event_output_dim = int(args.event_output_dim)
        self.sequence_encoder = MLPEncoder(
            sequence_input_dim,
            int(args.sequence_hidden_dim),
            self.branch_output_dim,
            float(args.dropout),
        )
        self.smiles_encoder = MLPEncoder(
            smiles_input_dim,
            int(args.smiles_hidden_dim),
            self.branch_output_dim,
            float(args.dropout),
        )
        self.event_encoder = MLPEncoder(
            event_dim,
            int(args.event_hidden_dim),
            self.event_output_dim,
            float(args.dropout),
        )
        fusion_input_dim = self.branch_output_dim * 2 + self.event_output_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, int(args.fusion_hidden_dim)),
            nn.GELU(),
            nn.LayerNorm(int(args.fusion_hidden_dim)),
            nn.Dropout(float(args.dropout)),
            nn.Linear(int(args.fusion_hidden_dim), int(args.fusion_output_dim)),
            nn.GELU(),
            nn.LayerNorm(int(args.fusion_output_dim)),
        )
        self.heads = nn.ModuleList(
            [nn.Linear(int(args.fusion_output_dim), 4) for _ in MAIN_HEADS]
        )


class TransformerFusion(nn.Module):
    def __init__(
        self,
        branch_dim: int,
        event_dim: int,
        model_dim: int,
        layers: int,
        heads: int,
        ff_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.sequence_projection = nn.Linear(branch_dim, model_dim)
        self.smiles_projection = nn.Linear(branch_dim, model_dim)
        self.event_projection = nn.Linear(event_dim, model_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, model_dim))
        self.modality_embedding = nn.Parameter(torch.zeros(1, 4, model_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.output_norm = nn.LayerNorm(model_dim)

    def forward(
        self,
        sequence_z: torch.Tensor,
        smiles_z: torch.Tensor,
        event_z: torch.Tensor,
    ) -> torch.Tensor:
        tokens = torch.stack(
            (
                self.sequence_projection(sequence_z),
                self.smiles_projection(smiles_z),
                self.event_projection(event_z),
            ),
            dim=1,
        )
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1) + self.modality_embedding
        return self.output_norm(self.encoder(tokens)[:, 0])


class FrozenFilterModel(AmpOrdinalBase):
    def __init__(
        self,
        *,
        sequence_input_dim: int,
        smiles_input_dim: int,
        event_dim: int,
        config: Mapping[str, Any],
    ) -> None:
        args = SimpleNamespace(
            disable_sequence_branch=False,
            disable_smiles_branch=False,
            disable_event_branch=False,
            branch_output_dim=int(config["branch_output_dim"]),
            event_output_dim=int(config["event_output_dim"]),
            fusion_output_dim=int(config["fusion_output_dim"]),
            sequence_hidden_dim=512,
            smiles_hidden_dim=512,
            event_hidden_dim=160,
            fusion_hidden_dim=512,
            toxicity_hidden_dim=128,
            dropout=0.25,
        )
        super().__init__(
            sequence_input_dim=sequence_input_dim,
            smiles_input_dim=smiles_input_dim,
            event_dim=event_dim,
            args=args,
        )
        fusion_name = str(config.get("fusion_type", "transformer_encoder"))
        self.fusion_type = "mlp" if fusion_name == "mlp" else "transformer"
        self.transformer_fusion: TransformerFusion | None
        if self.fusion_type == "transformer":
            self.transformer_fusion = TransformerFusion(
                args.branch_output_dim,
                args.event_output_dim,
                args.fusion_output_dim,
                int(config.get("fusion_layers", 2)),
                int(config.get("fusion_heads", 8)),
                int(config.get("fusion_ff_dim", 1024)),
                args.dropout,
            )
        else:
            self.transformer_fusion = None

        self.pair_loss_mode = str(config.get("pair_loss_mode", "ordinal"))
        self.pair_extra_feature_dim = int(config.get("pair_extra_feature_dim", 0) or 0)
        self.pair_interaction_mode = str(config.get("pair_interaction_mode", "diff"))
        self.pair_head_layers = max(1, int(config.get("pair_head_layers", 1)))
        self.pair_bilinear_rank = int(config.get("pair_bilinear_rank", 32))
        fusion_dim = args.fusion_output_dim
        interaction_dim = 0
        if self.pair_interaction_mode in {"hadamard", "hadamard_cosine"}:
            interaction_dim += fusion_dim
        if self.pair_interaction_mode in {"cosine", "hadamard_cosine"}:
            interaction_dim += 1
        if self.pair_interaction_mode == "bilinear":
            interaction_dim += self.pair_bilinear_rank
            self.pair_bilinear_u = nn.Linear(
                fusion_dim, self.pair_bilinear_rank, bias=False
            )
            self.pair_bilinear_v = nn.Linear(
                fusion_dim, self.pair_bilinear_rank, bias=False
            )
        else:
            self.pair_bilinear_u = None
            self.pair_bilinear_v = None

        pair_input_dim = (
            fusion_dim * 3
            + len(MAIN_HEADS)
            + self.pair_extra_feature_dim
            + interaction_dim
        )
        pair_output_dim = (
            1
            if self.pair_loss_mode == "regression"
            else 2
            if self.pair_loss_mode == "ordinal"
            else len(DIRECTION_LABELS)
        )
        pair_hidden_dim = int(config.get("pair_hidden_dim", 128))
        layers: list[nn.Module] = []
        in_dim = pair_input_dim
        for _ in range(self.pair_head_layers):
            layers.extend(
                (
                    nn.Linear(in_dim, pair_hidden_dim),
                    nn.GELU(),
                    nn.LayerNorm(pair_hidden_dim),
                    nn.Dropout(args.dropout),
                )
            )
            in_dim = pair_hidden_dim
        layers.append(nn.Linear(in_dim, pair_output_dim))
        self.pair_head = nn.Sequential(*layers)
        self.hemolysis_head = self._regression_head(args)
        self.cytotoxicity_head = self._regression_head(args)

    @staticmethod
    def _regression_head(args: SimpleNamespace) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(args.fusion_output_dim, args.toxicity_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(args.toxicity_hidden_dim),
            nn.Dropout(args.dropout),
            nn.Linear(args.toxicity_hidden_dim, 1),
        )

    def encode(
        self,
        sequence_values: torch.Tensor,
        smiles_values: torch.Tensor,
        event_values: torch.Tensor,
    ) -> torch.Tensor:
        sequence_z = self.sequence_encoder(sequence_values.float())
        smiles_z = self.smiles_encoder(smiles_values.float())
        event_z = self.event_encoder(event_values.float())
        if self.transformer_fusion is not None:
            return self.transformer_fusion(sequence_z, smiles_z, event_z)
        return self.fusion(torch.cat((sequence_z, smiles_z, event_z), dim=1))

    def mic_logits(self, representation: torch.Tensor) -> torch.Tensor:
        return torch.stack([head(representation) for head in self.heads], dim=1)

    def pair_output(
        self,
        parent_z: torch.Tensor,
        modified_z: torch.Tensor,
        head_indices: torch.Tensor,
    ) -> torch.Tensor:
        parts = [
            parent_z,
            modified_z,
            modified_z - parent_z,
            F.one_hot(head_indices, num_classes=len(MAIN_HEADS)).float(),
        ]
        if self.pair_interaction_mode in {"hadamard", "hadamard_cosine"}:
            parts.append(parent_z * modified_z)
        if self.pair_interaction_mode in {"cosine", "hadamard_cosine"}:
            parts.append(
                F.cosine_similarity(parent_z, modified_z, dim=-1, eps=1e-6).unsqueeze(1)
            )
        if self.pair_interaction_mode == "bilinear":
            assert self.pair_bilinear_u is not None
            assert self.pair_bilinear_v is not None
            parts.append(self.pair_bilinear_u(parent_z) * self.pair_bilinear_v(modified_z))
        if self.pair_extra_feature_dim:
            parts.append(
                torch.zeros(
                    (parent_z.shape[0], self.pair_extra_feature_dim),
                    dtype=parent_z.dtype,
                    device=parent_z.device,
                )
            )
        return self.pair_head(torch.cat(parts, dim=1))


def ordinal_probabilities(logits: torch.Tensor) -> torch.Tensor:
    thresholds = torch.sigmoid(logits).cummin(dim=-1).values
    return torch.cat(
        (
            1.0 - thresholds[..., :1],
            thresholds[..., :-1] - thresholds[..., 1:],
            thresholds[..., -1:],
        ),
        dim=-1,
    )


def pair_probabilities(output: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "ordinal":
        return ordinal_probabilities(output)
    if mode == "classification":
        return torch.softmax(output, dim=-1)
    delta = torch.tanh(output.squeeze(-1))
    neutral = (1.0 - delta.abs()).clamp(0.0, 1.0)
    improve = (-delta).clamp(0.0, 1.0)
    worsen = delta.clamp(0.0, 1.0)
    return torch.stack((improve, neutral, worsen), dim=-1)


@dataclass(frozen=True)
class Artifact:
    path: Path
    payload: Mapping[str, Any]

    @property
    def config(self) -> Mapping[str, Any]:
        return self.payload["model_config"]

    @property
    def input_metadata(self) -> Mapping[str, Any]:
        return self.payload["input_metadata"]


def load_artifact(path: Path) -> Artifact:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Checkpoint root is not a mapping: {path}")
    for key in ("state_dict", "model_config", "input_metadata", "toxicity_metadata"):
        if key not in payload:
            raise ValueError(f"Checkpoint {path} is missing {key}")
    if tuple(payload.get("main_heads", ())) != MAIN_HEADS:
        raise ValueError(f"Checkpoint family-head order does not match tool contract: {path}")
    return Artifact(path=path, payload=payload)


def instantiate_model(artifact: Artifact, device: torch.device) -> FrozenFilterModel:
    metadata = artifact.input_metadata
    sequence_dim = len(metadata["sequence_embedding_metadata"]["embedding_columns"])
    smiles_dim = len(metadata["smiles_embedding_metadata"]["embedding_columns"])
    event_meta = metadata["event_metadata"]
    event_dim = (
        len(event_meta["numeric_columns"])
        + len(event_meta.get("missing_flag_columns") or [])
        + sum(
            len(event_meta["category_levels"][column])
            for column in event_meta.get("categorical_columns") or []
        )
    )
    model = FrozenFilterModel(
        sequence_input_dim=sequence_dim,
        smiles_input_dim=smiles_dim,
        event_dim=event_dim,
        config=artifact.config,
    )
    model.load_state_dict(artifact.payload["state_dict"], strict=True)
    return model.eval().to(device)


def to_numpy(values: torch.Tensor) -> np.ndarray:
    return values.detach().float().cpu().numpy()
