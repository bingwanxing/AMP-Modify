"""Select the direct or shared-filesystem model transport."""

from __future__ import annotations

from generation.config import GenerationConfig
from generation.model_client import OpenAIModelClient


def create_model_client(config: GenerationConfig):
    if config.transport == "filesystem":
        from generation.relay import FilesystemRelayClient

        return FilesystemRelayClient(config)
    return OpenAIModelClient(config)
