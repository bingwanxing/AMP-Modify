"""Frozen-model screening tool for generated AMP modification candidates."""

from typing import Any


__all__ = ["SCREEN_AMP_CANDIDATES_TOOL", "execute_tool"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from filtering import tool

        return getattr(tool, name)
    raise AttributeError(name)
