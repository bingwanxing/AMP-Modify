from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from generation.config import GenerationConfig
from generation.endpoints import api_base_url, api_endpoint_url
from generation.model_client import OpenAIModelClient
from single_agent.model_client import _chat_url


class EndpointCompatibilityTests(unittest.TestCase):
    def test_planner_accepts_root_or_either_full_endpoint(self):
        for suffix in ("", "/", "/responses", "/responses/", "/chat/completions/"):
            with self.subTest(suffix=suffix):
                supplied = "https://gateway.example/v1" + suffix
                self.assertEqual(api_base_url(supplied), "https://gateway.example/v1")
                self.assertEqual(_chat_url(supplied), "https://gateway.example/v1/chat/completions")
                self.assertEqual(api_endpoint_url(supplied, "responses"), "https://gateway.example/v1/responses")

    def test_raw_generation_request_does_not_duplicate_endpoint(self):
        for mode, target in (("chat_completions", "chat/completions"), ("responses", "responses")):
            with self.subTest(mode=mode):
                client = OpenAIModelClient(GenerationConfig(
                    api_key="test-key", base_url="https://gateway.example/v1/responses/", api_mode=mode,
                ))
                client._client = None
                with patch("generation.model_client.urllib.request.urlopen") as mocked:
                    mocked.return_value.__enter__.return_value.read.return_value = b"{}"
                    client._raw_http_call("system", "prompt", {}, "test")
                self.assertEqual(mocked.call_args.args[0].full_url, f"https://gateway.example/v1/{target}")
