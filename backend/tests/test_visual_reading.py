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

    def test_detected_table_rechecks_wrong_numbers_and_keeps_its_crop_link(self):
        regions = self.discover("trial", self.version)["regions"]
        table = next(hit for hit in regions if hit["kind"] == "table")
        self.client.chat.completions.create.return_value.choices[0].message.content = (
            "本方法为 40%，下降 49.2 个百分点。【证据1】"
        )
        reply = self.ask("trial", self.request(rect=table["rect"], kind="table"))
        self.assertNotIn("40%", reply["answer"])
        self.assertIn("94.1 − 89.2 = 4.9", reply["answer"])
        self.assertIn("[1](#evidence-1)", reply["answer"])
        self.assertIn("已移除", reply["warning"])
        self.assertEqual(reply["sources"][0]["rects"], [table["rect"]])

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

    def test_skip_body_references_and_inline_prose_but_keep_numbered_assignment(self):
        layout_pdf(self.path, [
            (50, 700, 11, "Table 2 summarizes key statistics."),
            (50, 680, 11, "Figure 5 in Appendix A.5."),
            (50, 660, 11, "of stakeholder tuples s = (n, c), where"),
            (50, 640, 11, "N = 8 and K = 3 for the baseline."),
            (50, 620, 11, "x = y + 2 (3)"),
        ])
        hit, = self.discover("trial", pdf_version(self.path))["regions"]
        self.assertEqual(hit["kind"], "formula")
        self.assertIn("(3)", hit["label"])

    def test_subpanel_references_in_prose_do_not_create_extra_figures(self):
        layout_pdf(self.path, [
            (130, 520, 10, "Fig. 11. Execution traces of the two agents."),
            (100, 480, 11, "Figure 11-a shows the first agent making a series of requests."),
            (100, 464, 11, "Figure 11-b shows an example of a repeated action."),
            (100, 448, 11, "Figure 6 contrasts two successful runs."),
            (100, 432, 11, "Figure 5 (a) illustrates this distribution."),
            (130, 240, 10, "Figure 12-b. Measured error rates."),
        ], "100 540 420 150 re S\n100 260 420 120 re S")
        figures = self.discover("trial", pdf_version(self.path))["regions"]
        self.assertEqual([f["label"] for f in figures], [
            "Fig. 11. Execution traces of the two agents.",
            "Figure 12-b. Measured error rates.",
        ])

    def test_visual_batches_keep_figures_before_and_after_page_boundary(self):
        from PyPDF2 import PdfReader, PdfWriter
        from visual_reading import _SCAN_PAGES

        layout_pdf(self.path, [(130, 520, 10, "Fig. 1. Execution traces.")], "100 540 420 150 re S")
        sample = PdfReader(io.BytesIO(self.path.read_bytes())).pages[0]
        writer = PdfWriter()
        expected_pages = [_SCAN_PAGES-1, _SCAN_PAGES, 2*_SCAN_PAGES-3]
        for i in range(2*_SCAN_PAGES + 2):
            if i in expected_pages:
                writer.add_page(sample)
            else:
                writer.add_blank_page(650, 800)
        with self.path.open("wb") as stream:
            writer.write(stream)
        version = pdf_version(self.path)
        pages, offset = [], 0
        for next_offset in (_SCAN_PAGES, 2*_SCAN_PAGES, None):
            batch = self.discover("trial", version, offset)
            self.assertEqual(batch["skipped"], [])
            self.assertEqual(batch["next_offset"], next_offset)
            pages.extend(item["page_index"] for item in batch["regions"] if item["kind"] == "figure")
            offset = batch["next_offset"]
        self.assertEqual(pages, expected_pages)

    def test_only_join_unfinished_equations_at_the_column_break(self):
        from visual_equations import equation_regions
        rows = [("M = {rank(", (.25, .15, .52, .19)), ("x) ≤ k} (7)", (.56, .15, .82, .19))]
        merged, = equation_regions(rows, [], [])
        self.assertLess(merged[2][0], .25)
        self.assertGreater(merged[2][2], .82)
        self.assertTrue(merged[1].endswith("(7)"))
        rows[0] = ("x = 2", rows[0][1])
        self.assertEqual(len(list(equation_regions(rows, [], []))), 2)

    def test_numbered_fraction_recovers_detached_number_and_both_operands(self):
        layout_pdf(self.path, [
            (100, 750, 11, "We record predictions for the following evaluation."),
            (310, 714, 10, "TP"), (250, 706, 10, "Precision ="), (525, 706, 10, "(9)"),
            (299, 698, 10, "TP + FP"),
            (100, 677, 11, "Here we report an unrelated description."),
        ], "298 710 m 346 710 l S")
        version = pdf_version(self.path)
        eq, = self.discover("trial", version)["regions"]
        self.assertTrue(eq["label"].endswith("(9)"))
        x, top, right, bottom = eq["rect"]
        self.assertLess(x*650, 250)
        self.assertLess(top*800, 79)
        self.assertGreater(right*650, 535)
        self.assertGreater(bottom*800, 104)
        self.assertLess(bottom*800, 115)
        reply = self.ask("trial", self.request(version_id=version, rect=eq["rect"], kind="formula"))
        self.assertIn("FP", reply["source"]["excerpt"])
        self.assertNotIn("unrelated", reply["source"]["excerpt"])

    def test_exclude_pseudocode_table_cells_figure_labels_and_inline_statistics(self):
        from visual_equations import equation_regions
        rows = [
            ("Algorithm 2: Update", (.12, .101, .40, .113)),
            ("Input: counts", (.12, .12, .25, .13)),
            ("1: x ← y", (.20, .14, .29, .15)),
            ("z = x + 1", (.42, .16, .55, .17)),
            ("F1 = 2 TP (3)", (.34, .34, .62, .35)),
            ("p = 0.05", (.38, .45, .60, .46)),
            ("sequence as PTS(G, Φ) = p ∈ Φ.", (.12, .57, .49, .59)),
            ("https://example.test?id=123", (.28, .63, .69, .64)),
            ("1 = Very high", (.43, .69, .57, .70)),
            ("{s,r} ← L(c,P) (1)", (.35, .80, .90, .82)),
        ]
        boxes = [(0., .30, 1., .37), (0., .40, 1., .50)]
        rules = [(.12, y, .85) for y in (.10, .115, .23)]
        hit, = equation_regions(rows, boxes, rules)
        self.assertEqual(hit[1], "{s,r} ← L(c,P) (1)")

    def test_display_bands_preserve_numbered_system_and_separate_neighbours(self):
        from visual_equations import equation_regions
        rows = [
            ("z ∼ π(x)", (.40, .11, .55, .12)),
            ("v = V(z)", (.40, .124, .55, .134)),
            ("(8)", (.85, .124, .88, .134)),
            ("s = J(v)", (.40, .138, .55, .148)),
            ("x = 1", (.39, .31, .52, .32)),
            ("(9)", (.86, .31, .88, .32)),
            ("y = 2 (10)", (.39, .324, .88, .334)),
            ("p(x) ∝ exp(x)", (.38, .41, .56, .42)),
        ]
        system, first, second, unnumbered = equation_regions(rows, [], [])
        self.assertTrue(system[1].endswith("(8)"))
        self.assertLess(system[2][1], .11)
        self.assertGreater(system[2][3], .148)
        self.assertLessEqual(first[2][3], second[2][1])
        self.assertEqual(unnumbered[1], "p(x) ∝ exp(x)")

    def test_vector_figure_includes_all_caption_lines_but_no_following_prose(self):
        layout_pdf(self.path, [
            (100, 540, 10, "Figure 1. Comparison between automatic systems and human reviewers in our evaluation."),
            (100, 528, 10, "The first two panels show automatic systems and the third shows the manual approach,"),
            (100, 516, 10, "with scores from independent reviewers."),
            (100, 488, 10, "Unrelated paragraph explaining prior work in depth."),
        ], "100 565 440 175 re S")
        version = pdf_version(self.path)
        figure, = self.discover("trial", version)["regions"]
        self.assertIn("independent reviewers.", figure["label"])
        x, top, right, bottom = figure["rect"]
        self.assertLess(x * 650, 100)
        self.assertGreater(right * 650, 540)
        self.assertLess(top * 800, 60)
        self.assertGreater(bottom * 800, 286)
        self.assertLess(bottom * 800, 303)
        reply = self.ask("trial", self.request(version_id=version, rect=figure["rect"]))
        self.assertIn("independent reviewers", reply["source"]["excerpt"])
        self.assertNotIn("Unrelated", reply["source"]["excerpt"])

    def test_three_rule_table_stops_before_body_even_with_large_row_gap(self):
        layout_pdf(self.path, [
            (218, 730, 10, "Table 1: Comparison with previous benchmarks."),
            (105, 697, 10, "Dataset"), (445, 697, 10, "Resolved"),
            (105, 660, 10, "New benchmark"), (445, 660, 10, "93"),
            (105, 628, 10, "Unrelated prose immediately after the table."),
            (105, 616, 10, "Table 1 shows the performance of the new benchmark."),
        ], "\n".join(f"100 {y} m 550 {y} l S" for y in (710, 685, 650)))
        version = pdf_version(self.path)
        table, = self.discover("trial", version)["regions"]
        x, top, right, bottom = table["rect"]
        self.assertLess(x * 650, 100)
        self.assertGreater(right * 650, 550)
        self.assertLess(top * 800, 62)
        self.assertGreater(bottom * 800, 152)
        self.assertLess(bottom * 800, 163)
        reply = self.ask("trial", self.request(version_id=version, rect=table["rect"]))
        self.assertIn("93", reply["source"]["excerpt"])
        self.assertNotIn("Unrelated", reply["source"]["excerpt"])

    def test_caption_padding_follows_descenders_before_the_next_paragraph(self):
        from visual_bounds import _padded
        ink = Image.new("L", (500, 1000))
        ink.paste(255, (100, 486, 400, 504))  # visible ink extends 4 px past the PDF box
        ink.paste(255, (100, 516, 400, 530))
        bounds = _padded((.2, .1, .8, .5), (0., 1.), ink, .016)
        self.assertGreater(bounds[3], .506)
        self.assertLess(bounds[3], .516)

    def test_two_tables_with_captions_below_their_bottom_rules(self):
        layout_pdf(self.path, [
            (110, 704, 10, "First dataset"), (110, 664, 10, "First result"),
            (150, 630, 10, "Table 3: Comparison across all datasets and the three experimental conditions."),
            (245, 593, 10, "Second dataset"), (245, 563, 10, "Second result"),
            (150, 530, 10, "Table 4: Comparison across all datasets and the two resource budgets."),
        ], "\n".join(f"{x} {y} m {650-x} {y} l S" for x, ys in
                    [(100, (720, 690, 650)), (240, (620, 580, 550))] for y in ys))
        first, second = self.discover("trial", pdf_version(self.path))["regions"]
        self.assertTrue(first["label"].startswith("Table 3"))
        self.assertLess(first["rect"][1] * 800, 80)
        self.assertLess(first["rect"][3] * 800, 180)
        self.assertGreater(second["rect"][1] * 800, 172)
        self.assertGreater(second["rect"][3] * 800, 272)

    def test_side_by_side_figures_keep_their_own_captions(self):
        layout_pdf(self.path, [
            (50, 540, 10, "Figure 1: Accuracy on the first evaluation set."),
            (350, 540, 10, "Figure 2: Scores on an independent data set."),
            (350, 528, 10, "Each point is one run."),
        ], "50 560 240 130 re S\n350 560 240 165 re S")
        figures = self.discover("trial", pdf_version(self.path))["regions"]
        left, right = sorted(figures, key=lambda fig: fig["rect"][0])
        self.assertLess(left["rect"][2], .5)
        self.assertGreater(right["rect"][0], .5)
        self.assertNotIn("Each point", left["label"])
        self.assertIn("Each point", right["label"])

    def test_line_break_in_prose_does_not_add_duplicate_table(self):
        layout_pdf(self.path, [
            (100, 740, 10, "The evaluation results are grouped by task difficulty as detailed in"),
            (100, 728, 10, "Table 5. This ensures that tasks across different groups are fairly"),
            (100, 716, 10, "compared."),
            (223, 680, 10, "Table 5. Distribution of tasks by difficulty."),
            (110, 650, 10, "Dataset"), (110, 620, 10, "Results"),
        ], "\n".join(f"100 {y} m 550 {y} l S" for y in (665, 640, 610)))
        table, = self.discover("trial", pdf_version(self.path))["regions"]
        self.assertIn("Distribution of tasks", table["label"])
        self.assertGreater(table["rect"][1] * 800, 100)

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
