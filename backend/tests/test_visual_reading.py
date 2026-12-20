import base64
import io
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from PIL import Image
from pydantic import ValidationError

from pdf_evidence import pdf_version
from test_pdf_structure import layout_pdf
from visual_reading import RegionQuestion, create_visual_router, _citations, _vision_config


class VisualReadingTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "trial.pdf"
        grid = "\n".join(f"{x} 460 m {x} 520 l S" for x in (50, 150, 250))
        grid += "\n" + "\n".join(f"50 {y} m 250 {y} l S" for y in (460, 480, 500, 520))
        layout_pdf(self.path, [
            (56, 730, 10, "Unrelated private text"),
            (54, 532, 10, "Table 1: Measured accuracy"),
            (60, 506, 10, "Name"), (160, 506, 10, "Score"),
            (60, 486, 10, "Baseline"), (160, 486, 10, "89.2"),
            (60, 466, 10, "Ours"), (160, 466, 10, "94.1"),
            (50, 367, 12, "E = mc2 (1)"), (50, 120, 12, "Figure 2. Performance"),
        ], grid)
        self.version = pdf_version(self.path)
        self.client = MagicMock()
        self.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="提高 4.9 个百分点"))])
        router = create_visual_router(
            lambda: [{"id": "trial", "metadata": {"filename": "name.pdf"}}],
            lambda doc, version: self.path, lambda: self.client, "demo-text",
        )
        for route in router.routes:
            setattr(self, route.name, route.endpoint)

    def request(self, **overrides):
        fields = {"question": "比较结果", "rect": (.06, .33, .4, .43),
                  "page_index": 0, "version_id": self.version}
        return RegionQuestion(**{**fields, **overrides})

    def test_local_discovery_and_table_excerpts_use_exact_page_and_version(self):
        result = self.discover("trial", self.version)
        self.assertEqual(result["page_count"], 1)
        self.assertIsNone(result["next_offset"])
        self.assertEqual(result["skipped"], [])
        by_kind = {hit["kind"]: hit for hit in result["regions"]}
        self.assertEqual(set(by_kind), {"table", "formula", "figure"})
        table = by_kind["table"]
        self.assertFalse(table["estimated"])
        self.assertTrue(by_kind["figure"]["estimated"])
        self.assertIn("Table 1", table["label"])
        self.assertAlmostEqual(table["rect"][0], 49 / 650, places=6)
        reply = self.ask("trial", self.request(rect=table["rect"]))
        source = reply["source"]
        self.assertEqual(reply["mode"], "text")
        self.assertEqual(source["filename"], "name.pdf")
        self.assertEqual(source["document_version_id"], self.version)
        self.assertEqual(source["rects"], [table["rect"]])
        self.assertIn("Baseline | 89.2", source["excerpt"])
        self.assertIn("Ours | 94.1", source["excerpt"])
        self.assertEqual(source["excerpt"].count("94.1"), 1)
        self.assertIn("Table 1", source["excerpt"])
        self.assertIn("| --- | --- |", source["excerpt"])
        self.assertNotIn("Unrelated", source["excerpt"])
        prompt = self.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        self.assertIsInstance(prompt, str)
        self.assertNotIn("Unrelated", prompt)

    def test_actual_jpeg_render_and_vision_message_contain_only_crop(self):
        with Image.open(io.BytesIO(self.preview("trial", self.version, 0).body)) as preview:
            self.assertAlmostEqual(preview.width / preview.height, 650 / 800, places=2)
        env = {"VISION_MODEL": "demo-vl", "VISION_BASE_URL": "http://127.0.0.1:11434/v1"}
        with patch.dict(os.environ, env, clear=True), patch("visual_reading.OpenAI") as constructor:
            constructor.return_value.__enter__.return_value = self.client
            result = self.ask("trial", self.request(mode="vision"))
        self.assertEqual(result["mode"], "vision")
        kwargs = self.client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "demo-vl")
        message = kwargs["messages"][1]["content"]
        self.assertNotIn("Unrelated", message[0]["text"])
        data = message[1]["image_url"]["url"]
        self.assertTrue(data.startswith("data:image/jpeg;base64,"))
        with Image.open(io.BytesIO(base64.b64decode(data.partition(",")[2]))) as crop:
            self.assertAlmostEqual(crop.width / crop.height, .34*650 / (.10*800), delta=.01)

    def test_right_column_formula_is_separate_from_left_column_prose(self):
        lines = [(75, 680-i*15, 10, "Other material in the left column and more.") for i in range(6)]
        lines += [(365, 680-i*15, 10, "Formula description and assumptions.") for i in range(5)]
        lines.append((365, 605, 12, "x = 2y + 3 (8)"))
        layout_pdf(self.path, lines)
        hit, = self.discover("trial", pdf_version(self.path))["regions"]
        self.assertEqual(hit["kind"], "formula")
        self.assertGreater(hit["rect"][0], .50)
        self.assertNotIn("Other material", hit["label"])

    def test_reuse_only_configured_official_flash(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-only"}, clear=True):
            self.assertTrue(self.discover("trial", self.version)["vision_available"])
            os.environ["DEEPSEEK_BASE_URL"] = "https://custom.example"
            self.assertIsNone(_vision_config())
            os.environ.pop("DEEPSEEK_BASE_URL")
            os.environ["DEEPSEEK_MODEL"] = "deepseek-v4-pro"
            self.assertIsNone(_vision_config())
            os.environ["DEEPSEEK_MODEL"] = "deepseek-flash"
            os.environ["VISION_BASE_URL"] = "https://other.example/v1"
            os.environ["VISION_MODEL"] = "other"
            self.assertIsNone(_vision_config())
            os.environ["VISION_API_KEY"] = "other-key"
            self.assertEqual(_vision_config(), ("other", "https://other.example/v1", "other-key"))

    def test_citations_do_not_corrupt_intervals_or_array_indices(self):
        answer, sources = _citations("x[2] ∈ [0,1]【证据3】和[32,64]【证据1】【证据3】【证据99】",
                                     [{"id": "unused"}, {"id": "cited"}])
        self.assertEqual(sources, [{"id": "cited", "citation_number": 2}])
        self.assertIn("x[2] ∈ [0,1]", answer)
        self.assertIn("[32,64]", answer)
        self.assertEqual(answer.count("(#evidence-2)"), 2)
        self.assertNotIn("99", answer)

    def test_include_body_is_opt_in_and_only_returns_cited_matching_sources(self):
        router = create_visual_router(
            lambda: [{"id": "trial", "metadata": {"filename": "name.pdf"}}],
            lambda doc, version: self.path, lambda: self.client, "demo-text", search=object())
        ask = next(r.endpoint for r in router.routes if r.name == "ask")
        row = dict(id="trial", page_index=0, document_version_id=self.version,
                   rects=[[.2, .3, .4, .5]], excerpt="Relevant body")
        rows = [dict(row, document_version_id="stale", excerpt="wrong version"),
                dict(row, id="other", excerpt="other paper"), row, dict(row, excerpt="unused body")]
        self.client.chat.completions.create.return_value.choices[0].message.content = "说明【证据1】【证据2】"
        with patch("visual_reading.related_sources", return_value=rows) as search:
            ask("trial", self.request(include_context=True, mode="extract"))
            ask("trial", self.request())
            search.assert_not_called()
            result = ask("trial", self.request(include_context=True))
        prompt = self.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        self.assertIn("Relevant body", prompt)
        self.assertNotIn("wrong version", prompt)
        self.assertNotIn("other paper", prompt)
        self.assertEqual(result["sources"], [result["source"], dict(row, citation_number=2)])
        self.assertIn("[2](#evidence-2)", result["answer"])

    def test_local_extraction_works_without_a_model(self):
        result = self.ask("trial", self.request(mode="extract"))
        self.assertIn("Ours | 94.1", result["answer"])
        self.assertNotIn("Unrelated", result["answer"])
        self.client.chat.completions.create.assert_not_called()

    def test_invalid_or_empty_regions_do_not_call_model(self):
        for rect in [(-.1, 0, 1, 1), (0, .3, 1, .3), (.9, .2, .1, .3), (0, 0, 1.1, 1)]:
            with self.assertRaises(ValidationError):
                self.request(rect=rect)
        with patch.dict(os.environ, {}, clear=True):
            for request, status in [(self.request(page_index=1), 422), (self.request(mode="vision"), 503),
                                    (self.request(version_id="0"*64), 409), (self.request(rect=(.8, 0, 1, 1)), 422)]:
                with self.assertRaises(HTTPException) as exc:
                    self.ask("trial", request)
                self.assertEqual(exc.exception.status_code, status)
        self.client.chat.completions.create.assert_not_called()
