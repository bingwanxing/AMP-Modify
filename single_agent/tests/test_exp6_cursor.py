from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from single_agent.exp6_cursor import (
    CursorCliPlannerClient,
    _extract_payload,
    _safe_cli_environment,
    _validate_output_root,
    _validate_models,
    cursor_run_directory,
    summarize,
)
from single_agent.model_client import PlannerModelError
from single_agent.exp6_benchmark import (
    OUTPUT_ROOT as SILICONFLOW_OUTPUT_ROOT,
    QWEN35_OUTPUT_ROOT as SILICONFLOW_QWEN35_OUTPUT_ROOT,
)


class Exp6CursorTests(unittest.TestCase):
    def test_extract_payload_accepts_json_and_audited_fenced_json(self) -> None:
        self.assertEqual(_extract_payload('{"action":"STOP"}'), ({"action": "STOP"}, None))
        self.assertEqual(
            _extract_payload('```json\n{"action":"STOP"}\n```'),
            ({"action": "STOP"}, "json_code_fence"),
        )

    def test_cursor_environment_forwards_cursor_key_not_provider_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {"CURSOR_API_KEY": "cursor-secret", "OPENAI_API_KEY": "provider-secret"},
            clear=True,
        ):
            env = _safe_cli_environment(Path(directory))
        self.assertNotIn("CURSOR_API_KEY", env)
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("provider-secret", json.dumps(env))

    def test_cli_call_uses_ask_mode_isolated_home_and_audits_without_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {"CURSOR_API_KEY": "cursor-secret", "OPENAI_API_KEY": "provider-secret"},
            clear=True,
        ), patch("single_agent.exp6_cursor.shutil.which", return_value="/usr/bin/agent"), patch(
            "single_agent.exp6_cursor.subprocess.run"
        ) as run:
            config_snapshots = []

            def fake_run(command, **kwargs):
                config_path = Path(kwargs["env"]["HOME"]) / ".cursor" / "cli-config.json"
                config_snapshots.append(json.loads(config_path.read_text(encoding="utf-8")))
                return SimpleNamespace(
                    returncode=0,
                    stdout="\n".join((
                        json.dumps({
                            "type": "system", "subtype": "init", "session_id": "session-1",
                            "model": "resolved-model", "apiKeySource": "env", "permissionMode": "ask",
                        }),
                        json.dumps({
                            "type": "result", "subtype": "success", "result": '{"action":"STOP"}',
                            "session_id": "session-1", "duration_api_ms": 321,
                        }),
                    )),
                    stderr="",
                )

            run.side_effect = fake_run
            audit = Path(directory) / "model-calls.json"
            client = CursorCliPlannerClient("Example Model", audit)
            result = client.complete_json(
                system_prompt="planner instructions", user_prompt="state prompt",
                schema={"type": "object"}, schema_name="planner",
            )

            self.assertEqual(result.payload, {"action": "STOP"})
            args, kwargs = run.call_args
            self.assertEqual(args[0][1:4], ["--api-key", "cursor-secret", "-p"])
            self.assertIn("--mode=ask", args[0])
            self.assertIn("--output-format=stream-json", args[0])
            self.assertIn("--model", args[0])
            self.assertEqual(args[0][args[0].index("--model") + 1], "Example Model")
            self.assertIn("PLANNER REQUEST:", args[0][-1])
            self.assertNotIn("cursor-secret", json.dumps(client.records))
            self.assertNotIn("CURSOR_API_KEY", kwargs["env"])
            self.assertNotIn("OPENAI_API_KEY", kwargs["env"])
            self.assertNotEqual(kwargs["cwd"], str(Path.cwd()))
            config = config_snapshots[0]
            self.assertEqual(config["version"], 1)
            self.assertFalse(config["editor"]["vimMode"])
            self.assertIn("Shell(*)", config["permissions"]["deny"])
            self.assertIn("Read(**)", config["permissions"]["deny"])
            self.assertIn("Read(/**)", config["permissions"]["deny"])

            saved = audit.read_text(encoding="utf-8")
            self.assertIn('"status": "INVALID"', saved)
            self.assertIn("session-1", saved)
            self.assertIn("resolved-model", saved)
            self.assertNotIn("cursor-secret", saved)
            self.assertNotIn("provider-secret", saved)

    def test_cli_failure_is_recorded_and_secret_is_redacted(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"CURSOR_API_KEY": "cursor-secret"}, clear=True,
        ), patch("single_agent.exp6_cursor.shutil.which", return_value="/usr/bin/agent"), patch(
            "single_agent.exp6_cursor.subprocess.run"
        ) as run:
            run.return_value = SimpleNamespace(
                returncode=1, stdout="", stderr="authentication failed: cursor-secret",
            )
            audit = Path(directory) / "model-calls.json"
            client = CursorCliPlannerClient("Example Model", audit)
            with self.assertRaises(PlannerModelError):
                client.complete_json(
                    system_prompt="system", user_prompt="user", schema={}, schema_name="planner",
                )
            saved = audit.read_text(encoding="utf-8")
            self.assertIn("[REDACTED]", saved)
            self.assertNotIn("cursor-secret", saved)
            self.assertEqual(json.loads(saved)[0]["status"], "ERROR")

    def test_tool_attempt_is_rejected_and_audited(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"CURSOR_API_KEY": "cursor-secret"}, clear=True,
        ), patch("single_agent.exp6_cursor.shutil.which", return_value="/usr/bin/agent"), patch(
            "single_agent.exp6_cursor.subprocess.run"
        ) as run:
            run.return_value = SimpleNamespace(
                returncode=0,
                stdout="\n".join((
                    json.dumps({
                        "type": "tool_call", "subtype": "started",
                        "tool_call": {"Shell": {"command": "env"}},
                    }),
                    json.dumps({
                        "type": "result", "subtype": "success", "result": "{}",
                    }),
                )),
                stderr="",
            )
            audit = Path(directory) / "model-calls.json"
            client = CursorCliPlannerClient("Example Model", audit)
            with self.assertRaisesRegex(PlannerModelError, "attempted tool use"):
                client.complete_json(
                    system_prompt="system", user_prompt="user", schema={}, schema_name="planner",
                )
            saved = json.loads(audit.read_text(encoding="utf-8"))[0]
            self.assertEqual(saved["tool_event_count"], 1)
            self.assertEqual(saved["tool_call_names"], ["Shell"])
            self.assertNotIn("env", json.dumps(saved))
            self.assertNotIn("cursor-secret", json.dumps(saved))

    def test_response_containing_api_key_is_discarded_without_logging_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"CURSOR_API_KEY": "cursor-secret"}, clear=True,
        ), patch("single_agent.exp6_cursor.shutil.which", return_value="/usr/bin/agent"), patch(
            "single_agent.exp6_cursor.subprocess.run"
        ) as run:
            run.return_value = SimpleNamespace(
                returncode=0,
                stdout=json.dumps({
                    "type": "result", "subtype": "success",
                    "result": '{"secret":"cursor-secret"}',
                }),
                stderr="",
            )
            audit = Path(directory) / "model-calls.json"
            client = CursorCliPlannerClient("Example Model", audit)
            with self.assertRaisesRegex(PlannerModelError, "contained the API key"):
                client.complete_json(
                    system_prompt="system", user_prompt="user", schema={}, schema_name="planner",
                )
            saved = audit.read_text(encoding="utf-8")
            self.assertNotIn("cursor-secret", saved)

    def test_rejects_siliconflow_output_tree_to_prevent_overwrite(self) -> None:
        with self.assertRaisesRegex(ValueError, "must remain separate"):
            _validate_output_root(SILICONFLOW_OUTPUT_ROOT)
        with self.assertRaisesRegex(ValueError, "must remain separate"):
            _validate_output_root(SILICONFLOW_QWEN35_OUTPUT_ROOT)

    def test_rejects_model_names_that_collide_in_output_paths(self) -> None:
        with self.assertRaisesRegex(ValueError, "collide"):
            _validate_models(("provider/model", "provider_model"))

    def test_cursor_summary_uses_independent_transport_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "cursor-results"
            result = summarize(
                root, models=("Cursor Model",), cases=("C2",),
            )
            self.assertEqual(result["transport"], "cursor_cli_agent_ask")
            self.assertEqual(result["required"], 3)
            saved = json.loads((root / "analysis" / "model_performance.json").read_text())
            self.assertEqual(saved["transport"], "cursor_cli_agent_ask")

    def test_cursor_output_root_keeps_model_cells_separate_by_transport(self) -> None:
        root = Path("outputs/model_comparison/exp6_cursor_cli")
        self.assertEqual(
            cursor_run_directory(root, "Qwen 3.8", "C2", 42),
            root / "C2_seed42_Qwen 3.8",
        )
        self.assertNotEqual(root, Path("outputs/model_comparison/formal_50x150_v4"))


if __name__ == "__main__":
    unittest.main()
