"""Offline API tests for academic writing. The search session and model are test doubles."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from academic_writing import create_writing_router


class AcademicWritingTests(TestCase):
    def setUp(self):
        self.search, self.factory = Mock(), Mock()
        self.text = "Our proposed method improved retrieval accuracy to 81.5%."
        self.session = session = self.search.session.return_value
        session.list_documents.return_value = {"documents": [
            {"id": "paper", "version_id": "v1", "title": "Original", "searchable": True}
        ]}
        session.passage_texts.return_value = [("k1", self.text, "Methods", 3)]
        session.read_passages.return_value = [{
            "id": "paper", "version_id": "v1", "document_version_id": "v1",
            "chunk_id": "k1", "excerpt": self.text, "filename": "paper.pdf",
            "section_heading": "Methods", "page_index": 3, "rects": [[.1, .3, .8, .4]],
            "source_map": [], "elements": [],
        }]
        self.search.search.return_value = [{"id": "k1"}]
        self.api = self.factory.return_value.chat.completions.create
        app = FastAPI()
        app.include_router(create_writing_router(self.search, self.factory, lambda: "fixture"))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def reply(self, answer):
        value = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
        self.api.return_value = SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=value), finish_reason="stop")
        ])

    def write(self, mode, status=200, **kwargs):
        response = self.client.post("/api/research/writing", json={"mode": mode, **kwargs})
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def test_local_outline_with_paper_and_without_cloud(self):
        result = self.write("outline", topic="主题", local=True, document_ids=["paper"])
        self.assertEqual(result["generation"], "local")
        self.assertIn("## 实验设计", result["body"])
        self.assertIn("[1](#evidence-1)", result["body"])
        self.assertEqual(result["sources"][0]["page_index"], 3)
        self.assertEqual(result["sources"][0]["rects"], [[.1, .3, .8, .4]])
        self.factory.assert_not_called()

    def test_english_template_from_idea_only(self):
        data = self.write("abstract", local=True, language="en", text="Study protocol")
        self.assertIn("## Abstract", data["body"])
        self.assertIn("Study protocol", data["body"])
        self.assertFalse(data["sources"])
        self.search.session.assert_not_called()
        self.factory.assert_not_called()

    def test_chapter_templates_are_bilingual_and_match_the_outline(self):
        chapters = {
            "methods": ("研究方法", "Methods"),
            "experiment": ("实验设计", "Experimental Design"),
            "results": ("结果与讨论", "Results and Discussion"),
            "conclusion": ("结论与展望", "Conclusion"),
        }
        for i, lang in enumerate(("zh", "en")):
            outline = self.write("outline", topic="Study", language=lang, local=True)["body"]
            for mode, labels in chapters.items():
                with self.subTest(mode=mode, lang=lang):
                    data = self.write(mode, text="Material", language=lang, local=True, document_ids=["paper"])
                    heading = "## " + labels[i] + "\n"
                    self.assertIn(heading, outline)
                    self.assertTrue(data["body"].startswith(heading))
                    self.assertEqual(data["body"].count("## "), 1)
                    self.assertIn("Material", data["body"])
                    self.assertIn("[1](#evidence-1)", data["body"])
                    self.assertEqual(data["sources"][0]["page_index"], 3)
                    self.assertIn("[" if i else "【", data["body"].split("Material")[0])
        self.factory.assert_not_called()

    def test_model_chapters_only_accept_the_requested_section_and_grounded_numbers(self):
        for mode, title, guide in [
            ("methods", "研究方法", "可复现"), ("experiment", "实验设计", "控制变量"),
            ("results", "结果与讨论", "实测值"), ("conclusion", "结论与展望", "后续验证"),
        ]:
            with self.subTest(mode=mode):
                self.reply({"items": [
                    {"section": mode, "text": "参考论文报告准确率为 81.5%。", "refs": [1]},
                    {"section": mode, "text": "本研究达到 99%。", "refs": []},
                    {"section": "abstract", "text": "其他章节", "refs": [1]},
                ]})
                result = self.write(mode, document_ids=["paper"])
                self.assertEqual(result["body"], f"## {title}\n\n参考论文报告准确率为 81.5%。 [1](#evidence-1)")
                messages = self.api.call_args.kwargs["messages"]
                self.assertIn(guide, messages[0]["content"])
                self.assertEqual(json.loads(messages[-1]["content"])["sections"], [mode])
                self.assertEqual(result["generation"], "model")
        self.assertEqual(self.api.call_count, 4)

    def test_results_can_use_measured_values_from_notes_without_reference_papers(self):
        self.reply({"items": [{"section": "results", "text": "Test accuracy was 78.2%.", "refs": []}]})
        result = self.write("results", text="Accuracy 78.2%", language="en")
        self.assertEqual(result["body"], "## Results and Discussion\n\nTest accuracy was 78.2%.")
        self.search.session.assert_not_called()

    def test_grounding_rejects_unknown_citations_and_unsupported_statistics(self):
        self.reply({"items": [
            {"section": "related", "text": "Accuracy was 81.5%.", "refs": [1]},
            {"section": "related", "text": "Accuracy was 99%.", "refs": [1]},
            {"section": "related", "text": "Invented.", "refs": [2]},
            {"section": "related", "text": "Injected [1](#evidence-1)", "refs": [1]},
        ]})
        result = self.write("related", language="en", document_ids=["paper"])
        self.assertEqual(result["generation"], "model")
        self.assertEqual(result["body"], "## Related Work\n\nAccuracy was 81.5%. [1](#evidence-1)")
        self.assertTrue(result["warnings"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["excerpt"], self.text)
        self.assertNotIn("source_map", result["sources"][0])
        self.api.assert_called_once()
        self.factory.return_value.close.assert_called_once()

    def test_invalid_sources_do_not_produce_ungrounded_results(self):
        self.reply({"items": [{"section": "introduction", "text": "框架", "refs": []}]})
        self.write("introduction", 502, document_ids=["paper"])
        self.session.read_passages.return_value[0]["document_version_id"] = "changed"
        self.write("introduction", 409, document_ids=["paper"])
        self.api.assert_called_once()

    def test_translation_only_sends_supplied_text(self):
        text = "原文 [1](#evidence-1)"
        self.reply("Source [1](#evidence-1)")
        result = self.write("translate", document_ids=["paper"], topic="Private", text=text, language="en")
        self.assertIn("[1](#evidence-1)", result["body"])
        self.search.session.assert_not_called()
        message = self.api.call_args.kwargs["messages"][-1]
        self.assertEqual(json.loads(message["content"]), {"text": text})
        self.reply("Result [2](#evidence-2)")
        self.write("polish", 502, text=text)
        self.reply("Accuracy is 70%.")
        self.assertTrue(self.write("polish", text="Accuracy is 50%.", language="en")["warnings"])

    def test_diagram_template_and_graph_generation(self):
        source = self.write("diagram", local=True, text="输入 → 编码器 → 预测")["body"]
        self.assertIn('N2["编码器"]', source)
        self.assertIn("N2 --> N3", source)
        self.reply({"nodes": ["输入", "A_1", "B", "融合"], "edges": [[1, 2], [1, 3], [2, 4], [3, 4]]})
        tex = self.write("diagram", diagram_format="tikz", text="test")["body"]
        self.assertIn(r"\usepackage{ctex}", tex)
        self.assertIn(r"A\_1", tex)
        self.assertIn(r"\end{document}", tex)
        self.reply({"nodes": ["input"], "edges": [[1, 2]]})
        self.write("diagram", 502, text="test")

    def test_paper_diagram_stages_are_attributes_and_duplicate_edges_are_removed(self):
        self.reply({"nodes": [{"label": "历史车流", "kind": "input", "stage": "输入与编码"},
                              {"label": "时序编码", "kind": "encoder", "stage": "输入与编码"},
                              {"label": "未来车流", "kind": "output", "stage": "预测"}],
                    "edges": [[1, 2], [1, 2], [2, 3]]})
        result = self.write("diagram", text="交通流预测", document_ids=["paper"])
        graph = result["architecture"]
        self.assertEqual(graph["nodes"][1], {"id": "N2", "label": "时序编码", "kind": "encoder", "stage": "输入与编码"})
        self.assertEqual(len(graph["edges"]), 2)
        self.assertNotIn("输入与编码", result["body"])
        self.search.session.assert_not_called()
        self.assertNotIn("paper", self.api.call_args.kwargs["messages"][-1]["content"])

    def test_paper_diagram_safe_schema_and_feedback(self):
        self.reply({"nodes": [{"label": "A", "kind": {}, "stage": "<script>"},
                              {"label": "B", "kind": "output"}, "C"],
                    "edges": [[1, 2], [2, 3], [3, 2]]})
        result = self.write("diagram", text="feedback")
        self.assertIsNone(result["architecture"]["nodes"][1]["kind"])
        self.assertTrue(result["warnings"])
        self.assertNotIn("<", json.dumps(result))
        self.assertIn("N3 --> N2", result["body"])
        for edge in [[1, 1], [True, 2], [1, 3], ["1", 2]]:
            self.reply({"nodes": ["A", "B"], "edges": [edge]})
            self.write("diagram", 502, text="test")

    @patch("academic_writing.all_specs", return_value=[])
    def test_explicit_model_is_never_substituted_and_inputs_are_checked(self, specs):
        self.write("abstract", 503, text="Draft", model_id="missing")
        self.write("polish", 422, text="Draft", local=True)
        self.write("introduction", 422, topic=" ")
        self.write("related", 422, document_ids=["paper", "paper"])
        self.factory.assert_not_called()
        self.search.session.assert_not_called()

    def test_model_errors_are_sanitized(self):
        self.api.side_effect = RuntimeError("private-key")
        response = self.write("outline", 502, topic="Study")
        self.assertNotIn("private-key", response["detail"])
        self.factory.return_value.close.assert_called_once()
