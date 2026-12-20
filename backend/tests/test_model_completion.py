"""Contract tests for request formats. No real credentials or network access."""
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, MagicMock

import httpx
from openai import BadRequestError

from model_completion import complete, generation_error, stream_completion


class CompletionTest(TestCase):
    def setUp(self):
        self.client = MagicMock(base_url="https://api.deepseek.com/")
        self.client.responses.create.return_value = SimpleNamespace(status="completed", output_text='{"ok":true}')
        self.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="普通回答"))])
        self.model = "deepseek-flash"
        self.messages = [{"role": "user", "content": "return json"}]

    def test_official_format_includes_correct_image_and_output_settings(self):
        result = complete(self.client, self.model, self.messages, structured=True)
        self.assertEqual(result, '{"ok":true}')
        options = self.client.responses.create.call_args.kwargs
        self.assertEqual(options["text"]["format"]["type"], "json_object")
        self.assertEqual(options["reasoning"]["effort"], "none")
        url = "data:image/jpeg;base64,ZmFrZQ=="
        complete(self.client, self.model, [{"role": "user", "content": [
            {"type": "text", "text": "图 2"}, {"type": "image_url", "image_url": {"url": url}}]}])
        options = self.client.responses.create.call_args.kwargs
        self.assertNotIn("text", options)
        self.assertEqual(options["input"][0]["content"], [
            {"type": "input_text", "text": "图 2"}, {"type": "input_image", "image_url": url}])
        self.client.chat.completions.create.assert_not_called()

    def test_minimal_and_custom_endpoints_use_chat_without_extensions(self):
        for url, minimal in [("https://provider.example/v1", False), ("https://api.deepseek.com", True)]:
            self.client.base_url = url
            complete(self.client, self.model, self.messages, structured=True, minimal=minimal)
            self.client.chat.completions.create.assert_called_with(model=self.model, messages=self.messages)
        self.client.responses.create.assert_not_called()

    def test_errors_are_sanitized_and_never_trigger_another_model_call(self):
        response = httpx.Response(400, request=httpx.Request("POST", "https://api.deepseek.com/responses"))
        error = BadRequestError("private", response=response, body={"message": "unsupported image_url private"})
        self.client.responses.create.side_effect = error
        with self.assertRaises(BadRequestError):
            complete(self.client, self.model, self.messages)
        self.assertIn("图片", generation_error(error))
        self.assertNotIn("private", generation_error(error))
        self.client.responses.create.assert_called_once()
        self.client.chat.completions.create.assert_not_called()

    def test_provider_metadata_can_be_diagnosed_without_request_or_response_text(self):
        from model_settings import record_generation
        import model_settings
        rid = "201ba6b1-2303-45a6-9a27-910b95689c1f"
        response = httpx.Response(400, request=httpx.Request("POST", "https://api.deepseek.com/responses"))
        error = BadRequestError("private-key", response=response, body={"error": {
            "message": f"private-paper invalid parameter (request_id: {rid})",
            "code": "invalid_request_error", "param": "input[1].content[0].text"}})
        self.addCleanup(setattr, model_settings, "_last_generation", model_settings._last_generation)
        record_generation("https://api.deepseek.com", "Responses", error)
        note = model_settings._last_generation
        self.assertNotIn("private", note)
        for value in (rid, "invalid_request_error", "input[1].content[0].text", "HTTP 400"):
            self.assertIn(value, note)


class StreamCompletionTest(IsolatedAsyncioTestCase):
    def setUp(self):
        self.stream = MagicMock()
        self.stream.close = AsyncMock()
        self.create = AsyncMock(return_value=self.stream)
        self.client = MagicMock(base_url="https://api.deepseek.com/")
        self.client.responses.create = self.create
        self.client.chat.completions.create = self.create

    async def collect(self, events, **kwargs):
        self.stream.__aiter__.return_value = events
        return [part async for part in stream_completion(self.client, "deepseek-flash",
                                                         [{"role": "user", "content": "图 2"}], **kwargs)]

    async def test_responses_stream_emits_only_visible_deltas_once(self):
        parts = await self.collect([
            SimpleNamespace(type="response.reasoning_text.delta", delta="not answer"),
            SimpleNamespace(type="response.output_text.delta", delta="解释"),
            SimpleNamespace(type="response.output_text.delta", delta="模块"),
            SimpleNamespace(type="response.output_text.done", text="解释模块"),
            SimpleNamespace(type="response.completed"),
        ])
        self.assertEqual(parts, ["解释", "模块"])
        self.assertTrue(self.create.call_args.kwargs["stream"])
        self.assertIn("input", self.create.call_args.kwargs)
        self.stream.close.assert_awaited_once()

    async def test_chat_compatible_stream_and_finish(self):
        def event(content, finish=None):
            return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish)])
        parts = await self.collect([event(None), event("原文"), event("", "stop")], minimal=True)
        self.assertEqual(parts, ["原文"])
        self.assertEqual(set(self.create.call_args.kwargs), {"stream", "messages", "model"})
        self.stream.close.assert_awaited_once()

    async def test_truncated_or_broken_stream_never_returns_success(self):
        for ending in ([], [SimpleNamespace(type="response.incomplete")], [SimpleNamespace(type="response.failed")]):
            with self.assertRaises(ValueError):
                await self.collect([SimpleNamespace(type="response.output_text.delta", delta="部分"), *ending])
        self.assertEqual(self.stream.close.await_count, 3)
