from __future__ import annotations

import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from generation.config import GenerationConfig
from generation.model_client import OpenAIModelClient
from single_agent.model_client import DirectPlannerModelClient, PlannerModelConfig


class ReviewerSamplingConfigTests(unittest.TestCase):
    def test_generation_sdk_sends_seed_and_sampling_settings(self) -> None:
        config = GenerationConfig(api_key="fake", seed=43, temperature=1.0, top_p=1.0)
        client = object.__new__(OpenAIModelClient)
        client.config = config
        client._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: kwargs)),
            responses=SimpleNamespace(create=lambda **kwargs: kwargs),
        )
        for invocation in (client._chat_call, client._responses_call):
            payload = invocation("system", "user", {"type": "object"}, "test")
            self.assertEqual(payload["seed"], 43)
            self.assertEqual(payload["temperature"], 1.0)
            self.assertEqual(payload["top_p"], 1.0)

    def test_planner_direct_sends_seed_and_sampling_settings(self) -> None:
        config = PlannerModelConfig(api_key="fake", base_url="https://example.test/v1",
                                    seed=44, temperature=1.0, top_p=1.0)
        client = DirectPlannerModelClient(config)
        sent = {}

        def fake_open(request, *, timeout):
            sent.update(json.loads(request.data))
            return io.BytesIO(json.dumps({"id": "test", "model": "test-model", "choices": [
                {"message": {"content": '{"ok": true}'}}
            ]}).encode())

        with patch("single_agent.model_client.urllib.request.urlopen", side_effect=fake_open):
            result = client.complete_json(system_prompt="system", user_prompt="user",
                                          schema={"type": "object"}, schema_name="test")
        self.assertEqual(result.payload, {"ok": True})
        self.assertEqual(sent["seed"], 44)
        self.assertEqual(sent["temperature"], 1.0)
        self.assertEqual(sent["top_p"], 1.0)
        self.assertFalse(sent["response_format"]["json_schema"]["strict"])
        self.assertNotIn("enable_thinking", sent)

    def test_planner_direct_open_model_options_are_opt_in(self) -> None:
        config = PlannerModelConfig(
            api_key="fake", base_url="https://example.test/v1",
            schema_strict=True, enable_thinking=False,
        )
        sent = {}

        def fake_open(request, *, timeout):
            sent.update(json.loads(request.data))
            return io.BytesIO(json.dumps({
                "id": "test", "model": "test-model", "choices": [
                    {"message": {"content": '{"ok": true}'}}
                ],
            }).encode())

        with patch("single_agent.model_client.urllib.request.urlopen", side_effect=fake_open):
            result = DirectPlannerModelClient(config).complete_json(
                system_prompt="system", user_prompt="user",
                schema={"type": "object"}, schema_name="test",
            )
        self.assertEqual(result.payload, {"ok": True})
        self.assertTrue(sent["response_format"]["json_schema"]["strict"])
        self.assertIs(sent["enable_thinking"], False)
