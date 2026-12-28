from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import urllib.error
import unittest
from pathlib import Path
from unittest.mock import patch

from single_agent.exp6_pilot import (
    AuditedPlannerClient, _planner_request_slot, recover_prefixed_json, run_case,
)
from single_agent.model_client import PlannerModelConfig, PlannerModelError


class Exp6PilotTests(unittest.TestCase):
    def test_streaming_request_is_aggregated_and_audited(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "calls.json"
            client = AuditedPlannerClient(
                PlannerModelConfig(api_key="fake", stream=True), output,
            )
            stream_body = b"".join((
                b'data: {"id":"response-1","model":"test-model","choices":[{"delta":{"content":"{"},"finish_reason":null}]}\n\n',
                b'data: {"choices":[{"delta":{"content":"}"},"finish_reason":null}]}\n\n',
                b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
                b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":2}}\n\n',
                b"data: [DONE]\n\n",
            ))

            class FakeSSEResponse(io.BytesIO):
                headers = {"x-siliconcloud-trace-id": "provider-trace-1"}

            requests = []

            def fake_open(request, *, timeout):
                requests.append(request)
                return FakeSSEResponse(stream_body)

            with patch("single_agent.model_client.urllib.request.urlopen", side_effect=fake_open):
                client.complete_json(
                    system_prompt="system", user_prompt="user",
                    schema={"type": "object"}, schema_name="test",
                )

            sent = json.loads(requests[0].data)
            self.assertIs(sent["stream"], True)
            self.assertTrue(requests[0].get_header("X-trace-id"))
            saved = json.loads(output.read_text())[0]
            self.assertEqual(saved["raw_content"], "{}")
            self.assertEqual(saved["response_model"], "test-model")
            self.assertEqual(saved["finish_reason"], "stop")
            self.assertEqual(saved["usage"]["prompt_tokens"], 12)
            self.assertEqual(saved["stream_metrics"]["event_count"], 4)
            self.assertEqual(saved["stream_attempts"][0]["provider_trace_id"], "provider-trace-1")

    def test_streaming_read_timeout_retries_and_preserves_attempt_audit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "calls.json"
            client = AuditedPlannerClient(
                PlannerModelConfig(api_key="fake", stream=True), output,
                timeout_retry_limit=1,
            )

            class TimedOutResponse(io.BytesIO):
                def readline(self, *args):
                    raise TimeoutError("stream stalled")

            good_stream = b"".join((
                b'data: {"model":"test-model","choices":[{"delta":{"content":"{}"}}]}\n\n',
                b"data: [DONE]\n\n",
            ))
            requests = []

            def fake_open(request, *, timeout):
                requests.append(request)
                if len(requests) == 1:
                    return TimedOutResponse()
                return io.BytesIO(good_stream)

            with patch("single_agent.model_client.urllib.request.urlopen", side_effect=fake_open):
                with patch("single_agent.exp6_pilot.time.sleep"):
                    client.complete_json(
                        system_prompt="system", user_prompt="user",
                        schema={"type": "object"}, schema_name="test",
                    )

            saved = json.loads(output.read_text())[0]
            self.assertEqual(len(requests), 2)
            self.assertEqual(len(saved["timeout_retry_errors"]), 1)
            self.assertEqual([item["status"] for item in saved["stream_attempts"]], [
                "TIMEOUT", "RESPONSE_RECEIVED",
            ])
            self.assertNotEqual(
                saved["stream_attempts"][0]["request_trace_id"],
                saved["stream_attempts"][1]["request_trace_id"],
            )

    def test_streaming_requires_done_marker_to_avoid_accepting_partial_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            client = AuditedPlannerClient(
                PlannerModelConfig(api_key="fake", stream=True), Path(directory) / "calls.json",
            )
            partial = io.BytesIO(
                b'data: {"choices":[{"delta":{"content":"{}"}}]}\n\n'
            )
            with patch("single_agent.model_client.urllib.request.urlopen", return_value=partial):
                with self.assertRaisesRegex(PlannerModelError, r"before \[DONE\]"):
                    client.complete_json(
                        system_prompt="system", user_prompt="user",
                        schema={"type": "object"}, schema_name="test",
                    )
            self.assertEqual(json.loads((Path(directory) / "calls.json").read_text())[0]["status"], "ERROR")

    def test_streaming_setting_is_rejected_for_filesystem_transport(self) -> None:
        with self.assertRaisesRegex(ValueError, "require direct"):
            PlannerModelConfig(
                transport="filesystem", relay_dir="/tmp/queue", stream=True,
            ).validate()

    def test_prefixed_json_recovery_requires_complete_single_object(self) -> None:
        self.assertEqual(recover_prefixed_json("reasoning\n{\"action\":\"ANALYZE\"}  "),
                         '{"action": "ANALYZE"}')
        self.assertIsNone(recover_prefixed_json('{"action":"ANALYZE"}'))
        self.assertIsNone(recover_prefixed_json('reasoning\n{"action":"ANALYZE"} more'))
        self.assertIsNone(recover_prefixed_json('reasoning\n{"action":'))

    def test_audit_records_original_preamble_when_recovered(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "calls.json"
            client = AuditedPlannerClient(
                PlannerModelConfig(api_key="fake"), output, recover_json_preamble=True,
            )
            raw_content = 'thinking\n{"action":"ANALYZE"}'

            def fake_open(request, *, timeout):
                return io.BytesIO(json.dumps({
                    "model": "test-model", "choices": [{"message": {"content": raw_content}}],
                }).encode())

            with patch("single_agent.model_client.urllib.request.urlopen", side_effect=fake_open):
                result = client.complete_json(
                    system_prompt="system", user_prompt="user", schema={"type": "object"},
                    schema_name="test",
                )
            self.assertEqual(result.payload, {"action": "ANALYZE"})
            saved = json.loads(output.read_text())
            self.assertEqual(saved[0]["raw_content"], raw_content)
            self.assertEqual(saved[0]["transport_recovery"], "single_json_object_after_preamble")

    def test_audit_preserves_invalid_model_content_without_recording_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "calls.json"
            client = AuditedPlannerClient(PlannerModelConfig(api_key="secret-test-key"), output)

            def fake_open(request, *, timeout):
                return io.BytesIO(json.dumps({
                    "id": "test", "model": "test-model", "choices": [
                        {"message": {"content": '{"action":"ANALYZE"}'}, "finish_reason": "stop"}
                    ],
                }).encode())

            with patch("single_agent.model_client.urllib.request.urlopen", side_effect=fake_open):
                client.complete_json(
                    system_prompt="system", user_prompt="user",
                    schema={"type": "object"}, schema_name="test",
                )

            saved = json.loads(output.read_text())
            self.assertEqual(saved[0]["status"], "INVALID")
            self.assertEqual(saved[0]["raw_content"], '{"action":"ANALYZE"}')
            self.assertTrue(saved[0]["schema_issues"])
            self.assertNotIn("secret-test-key", output.read_text())

    def test_audit_records_unparseable_response(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "calls.json"
            client = AuditedPlannerClient(PlannerModelConfig(api_key="fake"), output)

            def fake_open(request, *, timeout):
                return io.BytesIO(json.dumps({
                    "id": "test", "model": "test-model", "choices": [
                        {"message": {"content": "not json"}, "finish_reason": "stop"}
                    ],
                }).encode())

            with patch("single_agent.model_client.urllib.request.urlopen", side_effect=fake_open):
                with self.assertRaises(PlannerModelError):
                    client.complete_json(
                        system_prompt="system", user_prompt="user",
                        schema={"type": "object"}, schema_name="test",
                    )

            saved = json.loads(output.read_text())
            self.assertEqual(saved[0]["status"], "ERROR")
            self.assertEqual(saved[0]["raw_content"], "not json")

    def test_transient_http_error_retries_and_is_audited(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "calls.json"
            client = AuditedPlannerClient(
                PlannerModelConfig(api_key="fake"), output, http_retry_limit=1,
            )
            response = io.BytesIO(json.dumps({
                "id": "test", "model": "test-model", "choices": [{
                    "message": {"content": "{}"}, "finish_reason": "stop",
                }],
            }).encode())
            calls = 0

            def fake_open(request, *, timeout):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise urllib.error.HTTPError(
                        request.full_url, 503, "busy", {}, io.BytesIO(b"overloaded"),
                    )
                return response

            with patch("single_agent.model_client.urllib.request.urlopen", side_effect=fake_open):
                with patch("single_agent.exp6_pilot.time.sleep"):
                    client.complete_json(
                        system_prompt="system", user_prompt="user",
                        schema={"type": "object"}, schema_name="test",
                    )

            saved = json.loads(output.read_text())
            self.assertEqual(calls, 2)
            self.assertEqual(saved[0]["http_retry_errors"][0]["status"], 503)
            self.assertEqual(saved[0]["status"], "INVALID")

    def test_read_timeout_retries_same_request_and_audits_each_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "calls.json"
            client = AuditedPlannerClient(
                PlannerModelConfig(api_key="fake"), output, timeout_retry_limit=2,
            )
            attempts = []

            class TimedOutResponse(io.BytesIO):
                def read(self, *args):
                    raise TimeoutError("The read operation timed out")

            def fake_open(request, *, timeout):
                attempts.append((request.data, timeout))
                if len(attempts) < 3:
                    return TimedOutResponse()
                return io.BytesIO(json.dumps({
                    "model": "test-model", "choices": [{"message": {"content": "{}"}}],
                }).encode())

            with patch("single_agent.model_client.urllib.request.urlopen", side_effect=fake_open):
                with patch("single_agent.exp6_pilot.time.sleep"):
                    client.complete_json(
                        system_prompt="system", user_prompt="user",
                        schema={"type": "object"}, schema_name="test",
                    )

            self.assertEqual(len(attempts), 3)
            self.assertEqual(attempts[0], attempts[1])
            self.assertEqual(attempts[1], attempts[2])
            saved = json.loads(output.read_text())
            self.assertEqual(len(saved), 1)
            self.assertEqual(len(saved[0]["timeout_retry_errors"]), 2)
            self.assertEqual(saved[0]["status"], "INVALID")

    def test_timeout_retry_exhaustion_stays_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "calls.json"
            client = AuditedPlannerClient(
                PlannerModelConfig(api_key="fake"), output, timeout_retry_limit=2,
            )
            with patch("single_agent.model_client.urllib.request.urlopen",
                       side_effect=TimeoutError("The read operation timed out")) as fake_open:
                with patch("single_agent.exp6_pilot.time.sleep"):
                    with self.assertRaises(PlannerModelError):
                        client.complete_json(
                            system_prompt="system", user_prompt="user",
                            schema={"type": "object"}, schema_name="test",
                        )
            self.assertEqual(fake_open.call_count, 3)
            saved = json.loads(output.read_text())
            self.assertEqual(len(saved[0]["timeout_retry_errors"]), 2)
            self.assertIn("timed out", saved[0]["error"])

    def test_non_timeout_network_error_is_not_retried(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "calls.json"
            client = AuditedPlannerClient(
                PlannerModelConfig(api_key="fake"), output, timeout_retry_limit=2,
            )
            with patch("single_agent.model_client.urllib.request.urlopen",
                       side_effect=urllib.error.URLError("connection refused")) as fake_open:
                with self.assertRaises(PlannerModelError):
                    client.complete_json(
                        system_prompt="system", user_prompt="user",
                        schema={"type": "object"}, schema_name="test",
                    )
            self.assertEqual(fake_open.call_count, 1)
            self.assertNotIn("timeout_retry_errors", json.loads(output.read_text())[0])

    def test_request_slots_limit_concurrent_threads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            lock_dir = Path(directory) / "slots"
            guard = threading.Lock()
            active = 0
            maximum = 0

            def occupy_slot(_):
                nonlocal active, maximum
                with _planner_request_slot(lock_dir, 1):
                    with guard:
                        active += 1
                        maximum = max(maximum, active)
                    time.sleep(0.01)
                    with guard:
                        active -= 1

            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=4) as executor:
                list(executor.map(occupy_slot, range(8)))
            self.assertEqual(maximum, 1)

    def test_refuses_to_overwrite_pilot_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                run_case("C2", "Qwen/Qwen3.8-27B", 42, Path(directory), 2)

    def test_provider_options_cannot_be_silently_ignored_by_relay(self) -> None:
        with self.assertRaisesRegex(ValueError, "require direct"):
            PlannerModelConfig(
                transport="filesystem", relay_dir="/tmp/queue", schema_strict=True,
            ).validate()
        with self.assertRaisesRegex(ValueError, "require direct"):
            PlannerModelConfig(
                transport="filesystem", relay_dir="/tmp/queue", enable_thinking=False,
            ).validate()


if __name__ == "__main__":
    unittest.main()
