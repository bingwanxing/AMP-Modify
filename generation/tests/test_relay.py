from __future__ import annotations

import json
import os
import stat
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from generation.config import GenerationConfig
from generation.model_client import ModelCallError, ModelResult
from generation.pipeline import CandidateGenerator
from generation.relay import FilesystemRelayClient, RelayPaths, RelayWorker


class RecordingFactory:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.configs: list[GenerationConfig] = []
        self.calls: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def __call__(self, config: GenerationConfig) -> "RecordingFactory":
        with self.lock:
            self.configs.append(config)
        return self

    def complete_json(self, **kwargs: Any) -> ModelResult:
        with self.lock:
            self.calls.append(kwargs)
        if self.fail:
            raise ModelCallError("upstream unavailable", transient=True)
        prompt = json.loads(kwargs["user_prompt"])
        if prompt.get("task") == "select_modification_instructions":
            payload = {
                "instructions": [
                    {"operation": {"type": prompt["modification_type"]},
                     "supporting_evidence_ids": [],
                     "selection_basis": "RULES_ONLY_NO_EVIDENCE"}
                ]
            }
        else:
            payload = {"value": "ok"}
        return ModelResult(payload, "relay-response", "fake-model", {"total_tokens": 1})


class ConcurrentEchoFactory:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def __call__(self, config: GenerationConfig) -> "ConcurrentEchoFactory":
        return self

    def complete_json(self, **kwargs: Any) -> ModelResult:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(0.05)
            payload = json.loads(kwargs["user_prompt"])
            return ModelResult(payload, None, "fake-model", None)
        finally:
            with self.lock:
                self.active -= 1


class RelayTests(unittest.TestCase):
    def _configs(self, queue_dir: Path) -> tuple[GenerationConfig, GenerationConfig]:
        login = GenerationConfig(
            api_key="login-only-secret",
            base_url="https://gateway.example/v1",
            transport="direct",
        )
        compute = GenerationConfig(
            api_key=None,
            base_url=None,
            transport="filesystem",
            relay_dir=str(queue_dir),
            relay_timeout_seconds=5,
        )
        return login, compute

    @staticmethod
    def _stop(worker_thread: threading.Thread, paths: RelayPaths) -> None:
        paths.stop.touch(mode=0o600, exist_ok=True)
        worker_thread.join(timeout=5)
        if worker_thread.is_alive():
            raise AssertionError("relay worker did not stop")

    def test_request_file_excludes_api_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            queue_dir = Path(temporary)
            login, compute = self._configs(queue_dir)
            client = FilesystemRelayClient(compute, poll_interval=0.01)
            result_holder: list[ModelResult] = []
            error_holder: list[BaseException] = []

            def call_client() -> None:
                try:
                    result_holder.append(
                        client.complete_json(
                            system_prompt="system",
                            user_prompt='{"task":"transport_test"}',
                            schema={"type": "object"},
                            schema_name="transport_test",
                        )
                    )
                except BaseException as exc:
                    error_holder.append(exc)

            client_thread = threading.Thread(target=call_client)
            client_thread.start()
            request_files: list[Path] = []
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and not request_files:
                request_files = list((queue_dir / "requests").glob("*.json"))
                time.sleep(0.01)
            self.assertEqual(len(request_files), 1)
            request_text = request_files[0].read_text(encoding="utf-8")
            self.assertNotIn("OPENAI_API_KEY", request_text)
            self.assertNotIn("login-only-secret", request_text)
            self.assertNotIn("gateway.example", request_text)
            self.assertEqual(stat.S_IMODE(os.stat(request_files[0]).st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(os.stat(queue_dir).st_mode), 0o700)

            factory = RecordingFactory()
            paths = RelayPaths(queue_dir)
            worker = RelayWorker(
                queue_dir, login, client_factory=factory, poll_interval=0.01
            )
            worker_thread = threading.Thread(target=worker.serve)
            worker_thread.start()
            client_thread.join(timeout=5)
            self._stop(worker_thread, paths)

            self.assertFalse(error_holder)
            self.assertEqual(result_holder[0].payload, {"value": "ok"})
            self.assertEqual(factory.configs[0].api_key, "login-only-secret")
            self.assertEqual(factory.configs[0].base_url, "https://gateway.example/v1")

    def test_model_error_is_propagated_to_compute_client(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            queue_dir = Path(temporary)
            login, compute = self._configs(queue_dir)
            paths = RelayPaths(queue_dir)
            worker = RelayWorker(
                queue_dir,
                login,
                client_factory=RecordingFactory(fail=True),
                poll_interval=0.01,
            )
            worker_thread = threading.Thread(target=worker.serve)
            worker_thread.start()
            try:
                with self.assertRaises(ModelCallError) as caught:
                    FilesystemRelayClient(compute, poll_interval=0.01).complete_json(
                        system_prompt="system",
                        user_prompt='{"task":"transport_test"}',
                        schema={"type": "object"},
                        schema_name="transport_test",
                    )
                self.assertTrue(caught.exception.transient)
                self.assertEqual(caught.exception.code, "MODEL_API_FAILED")
                self.assertIn("upstream unavailable", str(caught.exception))
            finally:
                self._stop(worker_thread, paths)

    def test_candidate_generator_runs_through_relay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            queue_dir = Path(temporary)
            login, compute = self._configs(queue_dir)
            factory = RecordingFactory()
            paths = RelayPaths(queue_dir)
            worker = RelayWorker(
                queue_dir, login, client_factory=factory, poll_interval=0.01
            )
            worker_thread = threading.Thread(target=worker.serve)
            worker_thread.start()
            try:
                result = CandidateGenerator(compute, sleep_fn=lambda _: None).generate(
                    {
                        "parent_sequence": "ACDEF",
                        "allowed_modifications": ["C_TERMINAL_AMIDATION"],
                        "candidate_budget": 1,
                        "design_objective": {
                            "target_family": "STAPHYLOCOCCACEAE",
                            "relative_to": "PARENT",
                            "objectives": [
                                {
                                    "property": "ANTIMICROBIAL_ACTIVITY",
                                    "desired_trend": "IMPROVE",
                                    "priority": 1,
                                }
                            ],
                        },
                    }
                )
            finally:
                self._stop(worker_thread, paths)

            self.assertEqual(result["status"], "SUCCESS")
            self.assertEqual(result["model"]["transport"], "filesystem")
            self.assertEqual(result["summary"]["model_call_count"], 1)
            self.assertEqual(
                result["candidates"][0]["operation"],
                {"type": "C_TERMINAL_AMIDATION"},
            )

    def test_concurrent_relay_responses_keep_request_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            queue_dir = Path(temporary)
            login, compute = self._configs(queue_dir)
            factory = ConcurrentEchoFactory()
            paths = RelayPaths(queue_dir)
            worker = RelayWorker(
                queue_dir,
                login,
                max_workers=4,
                client_factory=factory,
                poll_interval=0.01,
            )
            worker_thread = threading.Thread(target=worker.serve)
            worker_thread.start()
            results: dict[int, dict[str, Any]] = {}
            errors: list[BaseException] = []

            def invoke(index: int) -> None:
                try:
                    result = FilesystemRelayClient(
                        compute, poll_interval=0.01
                    ).complete_json(
                        system_prompt="system",
                        user_prompt=json.dumps({"index": index}),
                        schema={"type": "object"},
                        schema_name="concurrent_echo",
                    )
                    results[index] = result.payload
                except BaseException as exc:
                    errors.append(exc)

            clients = [threading.Thread(target=invoke, args=(index,)) for index in range(4)]
            try:
                for client in clients:
                    client.start()
                for client in clients:
                    client.join(timeout=5)
            finally:
                self._stop(worker_thread, paths)

            self.assertFalse(errors)
            self.assertGreater(factory.max_active, 1)
            self.assertEqual(results, {index: {"index": index} for index in range(4)})


if __name__ == "__main__":
    unittest.main()
