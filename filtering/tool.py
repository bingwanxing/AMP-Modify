"""Agent-facing function tool contract and dispatcher."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from filtering.config import MAIN_HEADS, PROJECT_ROOT
from filtering.service import ScreeningService


SCREEN_AMP_CANDIDATES_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "screen_amp_candidates",
    "description": (
        "Compile when needed and rank generated AMP modification candidates with the frozen "
        "M2/C-MLP/v8 jury. MIC effect guidance and HC50/IC50 soft warnings are "
        "written to a JSON report."
    ),
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "input_path",
            "target_family_head",
            "output_path",
            "top_k",
            "include_structure_duplicates",
        ],
        "properties": {
            "input_path": {
                "type": "string",
                "description": "Workspace-relative path to a generation or structure compilation JSON file.",
            },
            "target_family_head": {
                "type": "string",
                "enum": list(MAIN_HEADS),
            },
            "output_path": {
                "type": ["string", "null"],
                "description": "Workspace-relative report path, or null for a derived path.",
            },
            "top_k": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
            },
            "include_structure_duplicates": {
                "type": "boolean",
            },
        },
    },
    "strict": True,
}


def as_chat_completions_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            key: value
            for key, value in SCREEN_AMP_CANDIDATES_TOOL.items()
            if key not in {"type"}
        },
    }


def _workspace_path(value: str, *, must_exist: bool) -> Path:
    raw = Path(value)
    candidate = raw if raw.is_absolute() else PROJECT_ROOT / raw
    resolved = candidate.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError("Tool paths must stay inside the project workspace") from exc
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(f"Screening input does not exist: {resolved}")
    return resolved


def execute_tool(
    name: str,
    arguments: str | Mapping[str, Any],
    *,
    service: ScreeningService | None = None,
) -> dict[str, Any]:
    if name != SCREEN_AMP_CANDIDATES_TOOL["name"]:
        raise ValueError(f"Unknown tool: {name}")
    values = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
    input_path = _workspace_path(str(values["input_path"]), must_exist=True)
    requested_output = values.get("output_path")
    output_path = (
        _workspace_path(str(requested_output), must_exist=False)
        if requested_output
        else input_path.with_name(f"{input_path.stem}.screening.json")
    )
    top_k = int(values.get("top_k", 20))
    if not 1 <= top_k <= 100:
        raise ValueError("top_k must be between 1 and 100")
    runner = service or ScreeningService()
    report = runner.screen_file(
        input_path,
        output_path,
        target_family=str(values["target_family_head"]),
        include_structure_duplicates=bool(
            values.get("include_structure_duplicates", False)
        ),
    )
    shortlist = [
        {
            "candidate_id": row["candidate_id"],
            "rank": row["jury"]["rank"],
            "score_pair_first": row["jury"]["score_pair_first"],
            "modified_raw_expected_code": row["activity"][
                "modified_raw_expected_code"
            ],
            "raw_delta": row["effect"]["raw_delta"],
            "guidance_label": row["guidance"]["label"],
        }
        for row in report["candidates"][:top_k]
    ]
    return {
        "status": report["status"],
        "output_path": str(output_path.relative_to(PROJECT_ROOT)),
        "target_family_head": report["target_family_head"],
        "summary": report["summary"],
        "shortlist": shortlist,
    }
