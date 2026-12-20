"""Exercise the PDF streaming route in process, with a synthetic PDF and a fake model."""
import asyncio
import json
import os
import tempfile
import threading
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import MagicMock, patch

import httpx
from fastapi import FastAPI

from pdf_evidence import pdf_version
from test_pdf_structure import layout_pdf
from visual_reading import create_visual_router


class VisualStreamTest(IsolatedAsyncioTestCase):
    base = "/api/documents/demo/visual"
    path = base + "/ask/stream"

    def setUp(self):
        pdf = Path(self.enterContext(tempfile.TemporaryDirectory())) / "trial.pdf"
        layout_pdf(pdf, [(50, 700, 12, "Unrelated material"),
                         (50, 460, 12, "Figure 2. Conflict gate")])
        self.version = pdf_version(pdf)
        self.body = dict(version_id=self.version, page_index=0, rect=[.05, .35, .45, .5],
                         mode="vision", question="解释冲突门控的作用", kind="figure")
        self.enterContext(patch.dict(os.environ, {
            "VISION_MODEL": "mock-vision", "VISION_BASE_URL": "http://127.0.0.1:1/v1",
            "DEEPSEEK_BASE_URL": "http://127.0.0.1:1/v1", "DEEPSEEK_API_KEY": "test-only",
        }, clear=True))
        self.sdk = self.enterContext(patch("visual_reading.AsyncOpenAI"))
        self.enterContext(patch("visual_reading.OpenAI", side_effect=AssertionError("unexpected sync call")))
        self.stream = self.enterContext(patch("visual_reading.stream_completion", new_callable=MagicMock))
        self.app = FastAPI()
        self.app.include_router(create_visual_router(
            lambda: [{"id": "demo", "metadata": {"filename": pdf.name}}],
            lambda doc, version: pdf, MagicMock(), "mock-text", search=object(),
        ))

    async def asyncSetUp(self):
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://testserver"))

    async def events(self, producer, **overrides):
        self.stream.side_effect = producer
        response = await asyncio.wait_for(self.client.post(self.path, json={**self.body, **overrides}), 4)
        self.assertEqual(response.status_code, 200)
        self.assertIn("application/x-ndjson", response.headers["content-type"])
        events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
        self.assertEqual(events[0]["type"], "status")
        self.assertTrue(events[0]["message"])
        self.assertEqual(sum(e["type"] in ("done", "error") for e in events), 1)
        return events

    async def test_vision_emits_evidence_then_deltas_and_verifies_split_citations(self):
        info = await self.client.get(self.base, params={"version_id": self.version})
        self.assertTrue(info.json()["stream_available"])
        source = dict(id="demo", document_version_id=self.version, page_index=0,
                      rects=[[.05, .6, .45, .65]], excerpt="Used passage")
        candidates = [dict(source, document_version_id="old", excerpt="Wrong version"),
                      dict(source, excerpt="Unused passage"), source]
        parts = ["选区【证", "据1】\n门控范围 [0,1]【证据3】"]

        async def generate(client, model, messages, *, minimal=False):
            self.assertEqual(model, "mock-vision")
            prompt, image = messages[-1]["content"]
            self.assertIn("Used passage", prompt["text"])
            self.assertNotIn("Wrong version", prompt["text"])
            self.assertNotIn("Unrelated", prompt["text"])
            self.assertTrue(image["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            for part in parts:
                yield part

        with patch("visual_reading.related_sources", return_value=candidates):
            events = await self.events(generate, include_context=True)
        types = [e["type"] for e in events]
        self.assertLess(types.index("evidence"), types.index("delta"))
        evidence = events[types.index("evidence")]["sources"]
        self.assertEqual([s["excerpt"] for s in evidence], ["Unused passage", "Used passage"])
        self.assertEqual([e["text"] for e in events if e["type"] == "delta"], parts)
        self.assertEqual(types[-1], "done")
        result = events[-1]["result"]
        self.assertIn("[0,1][2](#evidence-2)", result["answer"])
        self.assertEqual(result["sources"][0]["rects"], [self.body["rect"]])
        self.assertIn("Conflict gate", result["source"]["excerpt"])
        self.assertNotIn("Unrelated", result["source"]["excerpt"])
        self.assertEqual([s["excerpt"] for s in result["sources"][1:]], ["Used passage"])
        self.assertEqual(self.sdk.call_args.kwargs["max_retries"], 0)

    async def test_timeout_before_first_text_releases_generator_and_allows_another_question(self):
        closed = asyncio.Event()

        async def stalled(*args, **kwargs):
            try:
                yield "  "
                yield "\n"
                await asyncio.Event().wait()
                yield "late"
            finally:
                closed.set()

        async def ready(*args, **kwargs):
            yield "可以继续提问【证据1】"

        with patch("visual_reading._FIRST_TEXT_TIMEOUT", .08):
            events = await self.events(stalled)
        self.assertEqual(events[-1]["type"], "error")
        self.assertTrue(events[-1]["message"])
        self.assertFalse(events[-1].get("partial"))
        self.assertNotIn("delta", [e["type"] for e in events])
        self.assertTrue(closed.is_set())
        self.stream.assert_called_once()
        next_events = await self.events(ready)
        self.assertEqual(next_events[-1]["type"], "done")

    async def test_idle_timeout_preserves_partial_answer_and_original_position(self):
        async def pause(*args, **kwargs):
            yield "已收到【证据1】"
            await asyncio.Event().wait()

        with patch("visual_reading._IDLE_TIMEOUT", .06):
            events = await self.events(pause)
        self.assertEqual(events[-1]["type"], "error")
        partial = events[-1]["partial"]
        self.assertIn("已收到[1](#evidence-1)", partial["answer"])
        self.assertEqual(partial["source"]["rects"], [self.body["rect"]])
        self.stream.assert_called_once()

    async def test_repeated_output_cannot_extend_the_overall_limit(self):
        async def endless(*args, **kwargs):
            while True:
                yield "继续回答"
                await asyncio.sleep(.02)

        with patch("visual_reading._TOTAL_TIMEOUT", .45), patch(
                "visual_reading._region_text", return_value="Figure 2"):
            events = await self.events(endless, mode="text")
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("总时限", events[-1]["message"])
        self.assertIn("继续回答", events[-1]["partial"]["answer"])
        self.sdk.return_value.__aexit__.assert_awaited_once()

    async def test_text_mode_failure_keeps_answer_but_hides_provider_details(self):
        async def interrupted(client, model, messages, *, minimal=False):
            self.assertIsInstance(messages[-1]["content"], str)
            self.assertTrue(minimal)
            yield "已收到的正文"
            raise RuntimeError("private-provider-error")

        events = await self.events(interrupted, mode="text", compatible=True)
        self.assertEqual(events[-1]["type"], "error")
        self.assertNotIn("private-provider-error", str(events))
        self.assertEqual(events[-1]["partial"]["answer"], "已收到的正文")
        self.assertTrue(events[-1]["partial"]["warning"])
        self.stream.assert_called_once()

    async def test_slow_local_extraction_never_submits_to_model(self):
        released = threading.Event()
        try:
            with patch("visual_reading._PREPARE_TIMEOUT", .06), patch(
                    "visual_reading._region_text", side_effect=lambda *_: released.wait(2)):
                events = await self.events(None, mode="text")
        finally:
            released.set()
        self.assertEqual(events[-1]["type"], "error")
        self.stream.assert_not_called()

    async def test_browser_disconnect_closes_model_stream_after_first_delta(self):
        # ASGITransport buffers the entire response. A simulated browser can disconnect
        # while the live route is still waiting for the next token.
        closed, received = asyncio.Event(), asyncio.Event()
        body = json.dumps(self.body).encode()

        async def generate(*args, **kwargs):
            try:
                yield "首段"
                await asyncio.Event().wait()
            finally:
                closed.set()

        async def receive():
            nonlocal body
            if body:
                payload, body = body, None
                return {"type": "http.request", "body": payload}
            await received.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            for line in message.get("body", b"").splitlines():
                if line and json.loads(line)["type"] == "delta":
                    received.set()

        self.stream.side_effect = generate
        scope = {"type": "http", "method": "POST", "scheme": "http", "path": self.path,
                 "asgi": {"version": "3.0", "spec_version": "2.3"}, "query_string": b"",
                 "headers": [(b"content-type", b"application/json")]}
        await asyncio.wait_for(self.app(scope, receive, send), 4)
        self.assertTrue(received.is_set())
        self.assertTrue(closed.is_set())
        self.sdk.return_value.__aexit__.assert_awaited_once()
        self.stream.assert_called_once()
