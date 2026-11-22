import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from core.llm import GenerationOptions, LLMError, create_client
from core.models import DomainModels


RESULT = {"publication_id": "SYNTHETIC", "result_id": "R1", "raw_value": "22.4"}


class KieTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.env_file = Path(folder) / ".env"
        self.enterContext(patch("core.llm._PROJECT_ENV", self.env_file))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.schema = DomainModels("solar")
        self.env_file.write_text(
            "KIE_API_KEY=synthetic-key\nKIE_MODEL=sample-model\n"
            "LLM_TIMEOUT=11.5\nLLM_MAX_TOKENS=640\n",
            encoding="utf-8",
        )

    def call(self, **kwargs):
        return create_client("kie").generate(
            system_prompt="Extract PCE.", user_prompt="PCE reached 22.4%.",
            response_model=self.schema.models["Result"],
            json_schema=self.schema.json_schema("Result"), **kwargs,
        )

    def mock_http(self, handler):
        import httpx
        from openai import OpenAI

        http = self.enterContext(httpx.Client(transport=httpx.MockTransport(handler)))
        return self.enterContext(patch("openai.OpenAI", side_effect=lambda **kw: OpenAI(http_client=http, **kw)))

    def test_responses_does_not_send_chat_parameters(self):
        import httpx

        def respond(request):
            payload = json.loads(request.content)
            self.assertEqual(str(request.url), "https://api.kie.ai/openai/v1/responses")
            self.assertEqual(request.headers["Authorization"], "Bearer synthetic-key")
            self.assertEqual(payload["model"], "override")
            self.assertEqual(payload["max_output_tokens"], 640)
            self.assertEqual(payload["input"][1]["content"], [
                {"type": "input_text", "text": "PCE reached 22.4%."},
            ])
            self.assertIn("publication_id", payload["input"][0]["content"][0]["text"])
            self.assertNotIn("messages", payload)
            self.assertNotIn("text", payload)
            return httpx.Response(200, json={"status": "completed", "output": [
                {"type": "reasoning", "content": "ignore"},
                {"type": "message", "content": [{"type": "output_text", "text": json.dumps(RESULT)}]},
            ]})

        sdk = self.mock_http(respond)
        os.environ["KIE_MODEL"] = "override"
        self.assertEqual(self.call().raw_value, "22.4")
        self.assertEqual(sdk.call_args.kwargs["timeout"], 11.5)
        self.assertEqual(sdk.call_args.kwargs["max_retries"], 0)
        self.assertNotIn("KIE_API_KEY", os.environ)

    def test_both_strict_payloads_and_model_specific_chat_path(self):
        import httpx

        def respond(request):
            payload = json.loads(request.content)
            if request.url.path.endswith("/responses"):
                spec = payload["text"]["format"]
                response = {"status": "completed", "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": json.dumps(RESULT)}]},
                ]}
            else:
                self.assertEqual(request.url.path, "/gpt-5-2/v1/chat/completions")
                self.assertEqual(payload["max_completion_tokens"], 70)
                self.assertNotIn("input", payload)
                spec = payload["response_format"]["json_schema"]
                response = {"choices": [{"message": {"content": json.dumps(RESULT)}, "finish_reason": "stop"}]}
            self.assertTrue(spec["strict"])
            self.assertEqual(spec["schema"], self.schema.json_schema("Result"))
            return httpx.Response(200, json=response)

        self.mock_http(respond)
        os.environ["KIE_STRUCTURED_OUTPUTS"] = "json_schema"
        self.assertEqual(self.call().result_id, "R1")
        os.environ.update(KIE_API_MODE="chat_completions", KIE_CHAT_TOKEN_FIELD="max_completion_tokens",
                          KIE_BASE_URL="https://api.kie.ai/gpt-5-2/v1")
        self.assertEqual(self.call(options=GenerationOptions(max_tokens=70)).result_id, "R1")

    def test_deepseek_flash_uses_its_responses_options_and_validates_json(self):
        import httpx

        def respond(request):
            payload = json.loads(request.content)
            self.assertEqual(str(request.url), "https://api.kie.ai/openai/v1/responses")
            self.assertEqual(payload["model"], "deepseek-v4-1-flash")
            self.assertEqual(payload["reasoning"], {"effort": expected_effort})
            self.assertTrue(payload["stream"])  # поток: против обрыва шлюза KIE на 125 с
            self.assertFalse({"max_output_tokens", "temperature", "text"} & payload.keys())
            return httpx.Response(200, json={"status": "completed", "output": [
                {"type": "reasoning", "summary": []},
                {"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]},
            ]})

        self.mock_http(respond)
        os.environ["KIE_MODEL"] = "deepseek-v4-1-flash"
        answer, expected_effort = RESULT, "low"
        self.assertEqual(self.call().result_id, "R1")
        expected_effort = "none"
        self.assertEqual(self.call(options=GenerationOptions(think=False, temperature=0.4)).result_id, "R1")
        answer, expected_effort = {**RESULT, "raw_value": 22.4}, "low"
        with self.assertRaises(LLMError) as e:
            self.call()
        self.assertEqual(e.exception.code, "schema_validation")

    def test_stream_request_can_return_a_json_envelope(self):
        import httpx

        def respond(request):
            self.assertTrue(json.loads(request.content)["stream"])
            envelope = {"status": "completed", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": json.dumps(RESULT)}]},
            ]}
            return httpx.Response(200, headers={"Content-Type": "application/json"},
                                  stream=httpx.ByteStream(json.dumps(envelope).encode()))

        self.mock_http(respond)
        self.assertEqual(self.call().raw_value, "22.4")

    def test_configuration_errors(self):
        for name, value, code in (
            ("KIE_API_KEY", "", "missing_token"),
            ("KIE_MODEL", "", "configuration"),
            ("KIE_API_MODE", "chat", "configuration"),
            ("KIE_BASE_URL", "https://api.kie.ai/openai/v1/responses", "configuration"),
            ("LLM_TIMEOUT", "NaN", "configuration"),
            ("LLM_MAX_TOKENS", "0", "configuration"),
        ):
            with self.subTest(name=name), patch.dict(os.environ, {name: value}), self.assertRaises(LLMError) as e:
                create_client("kie")
            self.assertEqual(e.exception.code, code)

    def test_http_and_body_errors_are_sanitized_and_not_retried(self):
        import httpx

        attempts = []

        def respond(request):
            attempts.append(request)
            if status is None:
                raise httpx.ReadTimeout("synthetic-key", request=request)
            return httpx.Response(status, json=body)

        self.mock_http(respond)
        for status, body, expected in (
            (401, {"error": "synthetic-key"}, "authorization"),
            (402, {}, "billing_required"),
            (200, {"code": 500, "msg": "Insufficient balance synthetic-key"}, "billing_required"),
            (200, {"error": {"code": "model_not_found"}}, "model_unavailable"),
            (200, {"code": 429}, "rate_limit"),
            (400, {"error": {"param": "response_format", "message": "synthetic-key"}}, "schema_validation"),
            (500, {}, "service_unavailable"),
            (None, {}, "timeout"),
        ):
            attempts.clear()
            with self.subTest(status=status, expected=expected), self.assertRaises(LLMError) as e:
                self.call()
            self.assertEqual(e.exception.code, expected)
            self.assertNotIn("synthetic-key", str(e.exception))
            self.assertEqual(len(attempts), 1)

    def test_invalid_envelope_model_json_and_pydantic(self):
        import httpx

        def respond(_request):
            return httpx.Response(200, content=body)

        self.mock_http(respond)
        os.environ["KIE_API_MODE"] = "chat_completions"
        for body, code in (
            (b"<html>", "invalid_response"),
            (b"{}", "invalid_response"),
            (b'{"choices":[{"message":{"content":"{"}}]}', "invalid_json"),
            (b'{"choices":[{"message":{"content":"{}"}}]}', "schema_validation"),
        ):
            with self.subTest(body=body), self.assertRaises(LLMError) as e:
                self.call()
            self.assertEqual(e.exception.code, code)

    def test_incomplete_response_reports_output_limit(self):
        import httpx

        def respond(_request):
            return httpx.Response(200, json={
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"output_tokens": 640, "output_tokens_details": {"reasoning_tokens": 80}},
            })

        self.mock_http(respond)
        with self.assertRaises(LLMError) as error:
            self.call()
        self.assertEqual(error.exception.code, "output_limit")
