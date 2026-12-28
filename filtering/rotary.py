"""Minimal torchtune 0.3 RoPE compatibility required by PeptideCLM-2."""

from __future__ import annotations

import importlib.util
import sys
import types
from importlib.machinery import ModuleSpec
from typing import Optional

import torch
from torch import nn


class RotaryPositionalEmbeddings(nn.Module):
    """BSD-licensed torchtune 0.3 RotaryPositionalEmbeddings implementation."""

    def __init__(
        self, dim: int, max_seq_len: int = 4096, base: int = 10_000
    ) -> None:
        super().__init__()
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len
        self.rope_init()

    def reset_parameters(self) -> None:
        self.rope_init()

    def rope_init(self) -> None:
        theta = 1.0 / (
            self.base
            ** (torch.arange(0, self.dim, 2)[: self.dim // 2].float() / self.dim)
        )
        self.register_buffer("theta", theta, persistent=False)
        self.build_rope_cache(self.max_seq_len)

    def build_rope_cache(self, max_seq_len: int = 4096) -> None:
        seq_idx = torch.arange(
            max_seq_len, dtype=self.theta.dtype, device=self.theta.device
        )
        idx_theta = torch.einsum("i, j -> ij", seq_idx, self.theta).float()
        cache = torch.stack((torch.cos(idx_theta), torch.sin(idx_theta)), dim=-1)
        self.register_buffer("cache", cache, persistent=False)

    def forward(
        self, x: torch.Tensor, *, input_pos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        seq_len = x.size(1)
        rope_cache = self.cache[:seq_len] if input_pos is None else self.cache[input_pos]
        xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
        rope_cache = rope_cache.view(-1, xshaped.size(1), 1, xshaped.size(3), 2)
        x_out = torch.stack(
            (
                xshaped[..., 0] * rope_cache[..., 0]
                - xshaped[..., 1] * rope_cache[..., 1],
                xshaped[..., 1] * rope_cache[..., 0]
                + xshaped[..., 0] * rope_cache[..., 1],
            ),
            -1,
        )
        return x_out.flatten(3).type_as(x)


def install_torchtune_rope_compat() -> None:
    """Expose only the API imported by the pinned PeptideCLM-2 model code."""
    if importlib.util.find_spec("torchtune") is not None:
        return
    package = types.ModuleType("torchtune")
    package.__path__ = []
    package.__spec__ = ModuleSpec("torchtune", loader=None, is_package=True)
    modules = types.ModuleType("torchtune.modules")
    modules.__spec__ = ModuleSpec("torchtune.modules", loader=None, is_package=False)
    modules.RotaryPositionalEmbeddings = RotaryPositionalEmbeddings
    package.modules = modules
    sys.modules["torchtune"] = package
    sys.modules["torchtune.modules"] = modules
