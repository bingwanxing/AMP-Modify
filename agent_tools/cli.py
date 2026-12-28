"""Minimal command-line adapter for inspecting and invoking agent tools."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agent_tools.tool import AGENT_TOOLS, execute_tool


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("arguments JSON must be an object")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list")
    call = subparsers.add_parser("call")
    call.add_argument("name", choices=[tool["name"] for tool in AGENT_TOOLS])
    call.add_argument("arguments", type=Path)
    args = parser.parse_args(argv)
    if args.command == "list":
        print(json.dumps(AGENT_TOOLS, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    try:
        print(
            json.dumps(
                execute_tool(args.name, _load_json(args.arguments)),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
