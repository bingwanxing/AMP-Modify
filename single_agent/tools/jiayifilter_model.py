"""Inference-only Ours-v8 architecture matching Jiayifilter V4 checkpoints."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


HEAD_COUNT = 7


class NumericMLP(nn.Module):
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
        if model_dim % heads:
            raise ValueError(
                f"fusion output dimension {model_dim} must be divisible by {heads} heads"
            )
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
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.modality_embedding, std=0.02)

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


class OursV8InferenceModel(nn.Module):
    """Minimal V4 graph needed for strict Ours-v8 checkpoint inference."""

    def __init__(
        self,
        *,
        sequence_input_dim: int,
        smiles_input_dim: int,
        event_dim: int,
        config: Mapping[str, Any],
    ) -> None:
        super().__init__()
        dropout = 0.25
        branch_dim = int(config.get("branch_output_dim", 192))
        event_output_dim = int(config.get("event_output_dim", 96))
        fusion_dim = int(config.get("fusion_output_dim", 256))
        self.use_sequence_branch = str(
            config.get("sequence_mode", "precomputed_esm2")
        ) != "disabled"
        self.use_smiles_branch = str(config.get("smiles_encoder", "precomputed")) != "disabled"
        self.use_event_branch = str(config.get("event_encoder", "numeric_mlp")) != "disabled"
        self.branch_output_dim = branch_dim
        self.event_output_dim = event_output_dim
        self.sequence_encoder = (
            NumericMLP(sequence_input_dim, 512, branch_dim, dropout)
            if self.use_sequence_branch
            else None
        )
        self.smiles_encoder = (
            NumericMLP(smiles_input_dim, 512, branch_dim, dropout)
            if self.use_smiles_branch
            else None
        )
        self.event_encoder = (
            NumericMLP(event_dim, 160, event_output_dim, dropout)
            if self.use_event_branch
            else None
        )
        self.fusion = nn.Sequential(
            nn.Linear(branch_dim * 2 + event_output_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, fusion_dim),
            nn.GELU(),
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
        )

        fusion_type = str(config.get("fusion_type", "transformer_encoder"))
        self.fusion_type = "transformer" if fusion_type.startswith("transformer") else fusion_type
        if self.fusion_type == "transformer":
            self.transformer_fusion: TransformerFusion | None = TransformerFusion(
                branch_dim,
                event_output_dim,
                fusion_dim,
                int(config.get("fusion_layers", 2)),
                int(config.get("fusion_heads", 8)),
                int(config.get("fusion_ff_dim", 1024)),
                dropout,
            )
        elif self.fusion_type == "mlp":
            self.transformer_fusion = None
        else:
            raise ValueError(f"unsupported Ours-v8 fusion type: {fusion_type!r}")

        self.mic_loss_mode = str(config.get("mic_loss_mode", "binary"))
        mic_output_dim = 1 if self.mic_loss_mode in {"binary", "regression"} else 4
        self.heads = nn.ModuleList(
            nn.Linear(fusion_dim, mic_output_dim) for _ in range(HEAD_COUNT)
        )
        if bool(config.get("mic_hybrid_adapter", False)):
            self.mic_hybrid_adapter: nn.Module | None = nn.Sequential(
                nn.Linear(fusion_dim, 512),
                nn.GELU(),
                nn.LayerNorm(512),
                nn.Dropout(dropout),
                nn.Linear(512, fusion_dim),
            )
            self.mic_hybrid_norm: nn.Module | None = nn.LayerNorm(fusion_dim)
        else:
            self.mic_hybrid_adapter = None
            self.mic_hybrid_norm = None

        self.pair_loss_mode = str(config.get("pair_loss_mode", "ordinal"))
        self.pair_extra_feature_dim = int(config.get("pair_extra_feature_dim", 0) or 0)
        self.pair_interaction_mode = str(config.get("pair_interaction_mode", "diff"))
        self.pair_head_type = str(config.get("pair_head_type", "standard"))
        self.potential_mode = str(config.get("potential_mode", "full_frozen"))
        pair_bilinear_rank = int(config.get("pair_bilinear_rank", 32))
        interaction_dim = 0
        if self.pair_interaction_mode in {"hadamard", "hadamard_cosine"}:
            interaction_dim += fusion_dim
        if self.pair_interaction_mode in {"cosine", "hadamard_cosine"}:
            interaction_dim += 1
        if self.pair_interaction_mode == "bilinear":
            interaction_dim += pair_bilinear_rank
            self.pair_bilinear_u: nn.Linear | None = nn.Linear(
                fusion_dim, pair_bilinear_rank, bias=False
            )
            self.pair_bilinear_v: nn.Linear | None = nn.Linear(
                fusion_dim, pair_bilinear_rank, bias=False
            )
        else:
            self.pair_bilinear_u = None
            self.pair_bilinear_v = None

        pair_input_dim = (
            fusion_dim * 3 + HEAD_COUNT + self.pair_extra_feature_dim + interaction_dim
        )
        pair_output_dim = (
            1
            if self.pair_loss_mode == "regression"
            else 2
            if self.pair_loss_mode == "ordinal"
            else 3
        )
        pair_hidden_dim = int(config.get("pair_hidden_dim", 128))
        pair_layers: list[nn.Module] = []
        current_dim = pair_input_dim
        for _ in range(max(1, int(config.get("pair_head_layers", 1)))):
            pair_layers.extend(
                (
                    nn.Linear(current_dim, pair_hidden_dim),
                    nn.GELU(),
                    nn.LayerNorm(pair_hidden_dim),
                    nn.Dropout(dropout),
                )
            )
            current_dim = pair_hidden_dim
        pair_layers.append(nn.Linear(current_dim, pair_output_dim))
        self.pair_head = nn.Sequential(*pair_layers)

        residual_hidden_dim = int(config.get("potential_residual_hidden_dim", pair_hidden_dim))
        self.potential_residual = nn.Sequential(
            nn.Linear(fusion_dim * 3 + HEAD_COUNT, residual_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(residual_hidden_dim),
            nn.Linear(residual_hidden_dim, 1),
        )
        active_toxicity_heads = set(
            config.get("active_toxicity_heads", ("hemolysis", "cytotoxicity"))
        )
        self.hemolysis_head = (
            self._toxicity_head(fusion_dim, dropout)
            if "hemolysis" in active_toxicity_heads
            else None
        )
        self.cytotoxicity_head = (
            self._toxicity_head(fusion_dim, dropout)
            if "cytotoxicity" in active_toxicity_heads
            else None
        )

    @staticmethod
    def _toxicity_head(fusion_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode(
        self,
        sequence_values: torch.Tensor,
        smiles_values: torch.Tensor,
        event_values: torch.Tensor,
    ) -> torch.Tensor:
        if self.sequence_encoder is None:
            sequence_z = torch.zeros(
                (sequence_values.shape[0], self.branch_output_dim),
                device=sequence_values.device,
            )
        else:
            sequence_z = self.sequence_encoder(sequence_values.float())
        if self.smiles_encoder is None:
            smiles_z = torch.zeros(
                (smiles_values.shape[0], self.branch_output_dim),
                device=smiles_values.device,
            )
        else:
            smiles_z = self.smiles_encoder(smiles_values.float())
        if self.event_encoder is None:
            event_z = torch.zeros(
                (event_values.shape[0], self.event_output_dim),
                device=event_values.device,
            )
        else:
            event_z = self.event_encoder(event_values.float())
        if self.transformer_fusion is not None:
            return self.transformer_fusion(sequence_z, smiles_z, event_z)
        return self.fusion(torch.cat((sequence_z, smiles_z, event_z), dim=1))

    def forward_with_representation(
        self,
        sequence_values: torch.Tensor,
        smiles_values: torch.Tensor,
        event_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        representation = self.encode(sequence_values, smiles_values, event_values)
        mic_representation = representation
        if self.mic_hybrid_adapter is not None:
            assert self.mic_hybrid_norm is not None
            mic_representation = self.mic_hybrid_norm(
                representation + self.mic_hybrid_adapter(representation)
            )
        logits = torch.stack(
            [head(mic_representation) for head in self.heads],
            dim=1,
        )
        return representation, logits

    def _selected_mic_value(
        self,
        logits: torch.Tensor,
        head_indices: torch.Tensor,
    ) -> torch.Tensor:
        rows = torch.arange(len(head_indices), device=logits.device)
        selected = logits[rows, head_indices.long()]
        if self.mic_loss_mode == "binary":
            return -selected.squeeze(-1)
        if self.mic_loss_mode == "regression":
            return selected.squeeze(-1)
        thresholds = torch.sigmoid(selected).cummin(dim=1).values
        probabilities = torch.cat(
            (
                1.0 - thresholds[:, :1],
                thresholds[:, :-1] - thresholds[:, 1:],
                thresholds[:, -1:],
            ),
            dim=1,
        )
        codes = torch.arange(5, device=logits.device, dtype=probabilities.dtype)
        return probabilities @ codes

    def pair_output(
        self,
        parent_z: torch.Tensor,
        modified_z: torch.Tensor,
        head_indices: torch.Tensor,
        pair_extra_features: torch.Tensor | None = None,
        parent_mic_logits: torch.Tensor | None = None,
        modified_mic_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        family_one_hot = F.one_hot(head_indices, num_classes=HEAD_COUNT).float()
        if self.pair_head_type == "potential_residual":
            if parent_mic_logits is None or modified_mic_logits is None:
                raise ValueError("potential-residual pair inference requires MIC logits")
            potential_delta = self._selected_mic_value(
                modified_mic_logits, head_indices
            ) - self._selected_mic_value(parent_mic_logits, head_indices)
            if self.potential_mode == "full_frozen":
                potential_delta = potential_delta.detach()
            elif self.potential_mode == "residual_only":
                potential_delta = torch.zeros_like(potential_delta)
            elif self.potential_mode == "potential_only":
                return potential_delta.unsqueeze(1)
            elif self.potential_mode != "full_joint":
                raise ValueError(f"unsupported potential mode: {self.potential_mode!r}")

            def residual(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
                values = torch.cat((left, right, right - left, family_one_hot), dim=1)
                return self.potential_residual(values).squeeze(1)

            antisymmetric = 0.5 * (
                residual(parent_z, modified_z) - residual(modified_z, parent_z)
            )
            return (potential_delta + antisymmetric).unsqueeze(1)

        parts = [parent_z, modified_z, modified_z - parent_z, family_one_hot]
        if self.pair_interaction_mode in {"hadamard", "hadamard_cosine"}:
            parts.append(parent_z * modified_z)
        if self.pair_interaction_mode in {"cosine", "hadamard_cosine"}:
            parts.append(
                F.cosine_similarity(parent_z, modified_z, dim=-1, eps=1e-6).unsqueeze(1)
            )
        if self.pair_interaction_mode == "bilinear":
            assert self.pair_bilinear_u is not None and self.pair_bilinear_v is not None
            parts.append(self.pair_bilinear_u(parent_z) * self.pair_bilinear_v(modified_z))
        if self.pair_extra_feature_dim:
            if pair_extra_features is None or pair_extra_features.shape[1] == 0:
                pair_extra_features = torch.zeros(
                    (parent_z.shape[0], self.pair_extra_feature_dim),
                    device=parent_z.device,
                )
            parts.append(pair_extra_features.float())
        return self.pair_head(torch.cat(parts, dim=1))

    def toxicity_output(self, representation: torch.Tensor, task: str) -> torch.Tensor:
        head = self.hemolysis_head if task == "hemolysis" else self.cytotoxicity_head
        if head is None:
            raise ValueError(f"Ours-v8 toxicity head is disabled: {task}")
        return head(representation).squeeze(1)
