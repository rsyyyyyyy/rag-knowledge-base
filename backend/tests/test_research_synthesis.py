"""Local synthetic PDFs represented by their indexed text and geometry. No real network calls."""
import io
import json
import tempfile
from pathlib import Path
from threading import RLock
import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from docx import Document
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import httpx
from openai import BadRequestError, NotFoundError

from catalog import Catalog
from ingest_store import IngestStore
from knowledge_search import KnowledgeSearchService
from research_synthesis import _local_spans, _window, create_synthesis_router
from local_translation import describe, translate


class ResearchSynthesisTest(TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        catalog = Catalog(root)
        catalog.initialize()
        catalog.save("documents", [
            {"id": key, "metadata": {"filename": key + ".pdf", "title": key.upper()}}
            for key in ["a", "b", "unindexed"]
        ])
        store = IngestStore(catalog)
        store.initialize()
        self.store, self.root = store, root
        self.text = {}
        for key, value in (("a", 55), ("b", 65)):
            path = root / (key + ".pdf")
            path.write_bytes(b"fixture")
            version = "version-" + key
            self.text[key] = f"Our method achieved accuracy of {value}%."
            sections = [("Abstract", "The method can predict user actions."),
                        ("Methods", "Design details.\n" + self.text[key]),
                        ("Limitations", "Our study was limited to indoor scenes.")]
            records = [
                (key + str(n), text, {
                    "chunk_index": n, "page_index": n, "section_heading": heading,
                    "version_id": version, "rects_json": json.dumps([[0, .1, 1, .2], [0, .2, 1, .3]]
                                                                   if n == 1 else [[0, .1, 1, .2]]),
                }) for n, (heading, text) in enumerate(sections)
            ]
            store.adopt_legacy(key, version, path, "generation-" + key, records, False)

        collection = Mock()
        collection.query.return_value = {"ids": [[]], "distances": [[]]}
        search = KnowledgeSearchService(SimpleNamespace(store=store, index_lock=RLock(), collection=collection))
        self.collection = collection
        self.factory = Mock()
        self.completion = self.factory.return_value.chat.completions.create
        self.completion.side_effect = self._complete
        self.items = lambda refs: []
        app = FastAPI()
        app.include_router(create_synthesis_router(search, self.factory, "fixture"))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def _complete(self, **kwargs):
        data = json.loads(kwargs["messages"][-1]["content"])
        self.assertEqual([p["title"] for p in data["papers"]], ["B", "A"])
        refs = {}
        for row in data["passages"]:
            key = ("b", "a")[row["paper"] - 1]
            if self.text[key].replace(" ", "") in row["text"].replace(" ", ""):
                refs[key] = {"number": row["number"], "quote": self.text[key]}
            if "limited" in row["text"]:
                refs[key + "-limitation"] = {"number": row["number"], "quote": row["text"]}
        payload = json.dumps({"items": self.items(refs)})
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                                                        message=SimpleNamespace(content=payload))])

    def generate(self, mode="compare", **kwargs):
        payload = {"document_ids": ["b", "a"], "dimensions": ["研究方法"], "mode": mode, **kwargs}
        return self.client.post("/api/research/synthesize", json=payload)

    def test_compare_validates_document_quote_numbers_and_page_geometry(self):
        self.items = lambda refs: [
            {"paper": 2, "dimension": "研究方法", "text": "错误的论文", "evidence": [refs["b"]]},
            {"paper": 2, "dimension": "研究方法", "text": "准确率 77%", "evidence": [refs["a"]]},
            {"paper": 2, "dimension": "研究方法", "text": "错误引句",
             "evidence": [{**refs["a"], "quote": "This quote does not exist."}]},
            {"paper": 1, "dimension": "研究方法", "text": "准确率 65%", "evidence": [refs["b"]]},
        ]
        response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(len(result["sources"]), 1)
        first = result["sources"][0]
        self.assertEqual(first["id"], "b")
        self.assertEqual(first["page_index"], 1)
        self.assertEqual(first["version_id"], "version-b")
        self.assertEqual(first["rects"], [[0, .2, 1, .3]])
        self.assertEqual(first["excerpt"], self.text["b"])
        self.assertEqual(result["rows"][0]["cells"][0]["citations"], [1])
        self.assertEqual(result["rows"][0]["cells"][1]["citations"], [])
        self.assertNotIn("77%", result["markdown"])
        self.assertIn("[1](#evidence-1)", result["markdown"])
        self.assertTrue(result["warnings"])
        self.assertEqual(self.completion.call_count, 1)

    def test_review_cites_both_papers_and_deduplicates_identical_spans(self):
        self.items = lambda refs: [
            {"section": "结果", "text": "两篇研究报告的准确率分别为 65% 和 55%。",
             "evidence": [refs["b"], refs["a"]]},
            {"section": "结果", "text": "第一篇为 65%。", "evidence": [refs["b"]]},
        ]
        result = self.generate("review").json()
        self.assertEqual([s["id"] for s in result["sources"]], ["b", "a"])
        self.assertEqual(result["markdown"].count("## 结果"), 1)
        self.assertEqual(result["markdown"].count("[1](#evidence-1)"), 2)
        self.assertIn("[2](#evidence-2)", result["markdown"])
        self.assertFalse(result["warnings"])

    def test_gaps_distinguishes_hypotheses_from_observations(self):
        self.items = lambda refs: [
            {"text": "两篇研究均仅测试室内环境。", "idea": "是否能泛化到室外？", "experiment": "比较室内室外准确率。",
             "evidence": [refs["a-limitation"], refs["b-limitation"]]},
        ]
        result = self.generate("gaps").json()
        self.assertIn("跨文献线索", result["markdown"])
        self.assertIn("待验证假设", result["markdown"])
        self.assertIn("建议验证方法", result["markdown"])
        self.assertEqual(len(result["sources"]), 2)
        self.assertTrue(all(s["page_index"] == 2 for s in result["sources"]))

    def performance_papers(self):
        # No 'Limitations' section, no spaces between words, and a table between two pages.
        for key in ("a", "b"):
            self.text[key] = ("OnMIntRec2.0themodelobtainsanACCof60.82%." if key == "a"
                              else "On MIntRec 2.0 the model improves F1 by 2.91 points.")
            chunks = [("Abstract", "Our method improves accuracy on MIntRec2.0."),
                      ("MainResults", self.text[key]),
                      ("MainResults", "MIntRec2.0 ACC F1\n" + "11.12 13.14 " * 40),
                      ("References", "An unrelated study has 99.99% on MIntRec2.0.")]
            records = [(f"new-{key}-{i}", text, dict(chunk_index=i, page_index=i+4,
                        section_heading=section, version_id="version-"+key, rects_json="[[0,0.1,1,0.2]]"))
                       for i, (section, text) in enumerate(chunks)]
            self.store.adopt_legacy(key, "version-"+key, self.root / (key+".pdf"), "updated-"+key, records, False)

    def test_gaps_without_limitations_returns_verified_per_paper_results(self):
        self.performance_papers()
        self.factory.side_effect = HTTPException(503)
        result = self.generate("gaps", topic="在 MIntRec2.0 数据集上进行的性能提升",
                               dimensions=["研究方法", "创新点", "局限性"])
        self.assertEqual(result.status_code, 200, result.text)
        data = result.json()
        self.assertEqual({s["id"] for s in data["sources"]}, {"a", "b"})
        self.assertTrue(all(s["page_index"] == 5 and s["rects"] for s in data["sources"]))
        self.assertIn("2.91", data["markdown"])
        self.assertIn("60.82%", data["markdown"])
        self.assertNotIn("99.99%", data["markdown"])
        self.assertNotIn("11.12", data["markdown"])
        self.assertIn("本地建议", data["markdown"])

    def test_gaps_keeps_valid_analysis_and_supplements_the_other_paper(self):
        self.performance_papers()
        self.items = lambda refs: [
            dict(text="MIntRec 2.0 上准确率为 60.82%。", idea="逐一移除模块。", experiment="固定输入条件。",
                 evidence=[dict(number=str(refs["a"]["number"]), quote=refs["a"]["quote"])]),
            dict(text="MIntRec 2.0 上提高了 98.88。", idea="错误假设", experiment="无效", evidence=[refs["b"]]),
        ]
        data = self.generate("gaps", topic="MIntRec2.0 性能提升", dimensions=["实验结果"]).json()
        self.assertEqual({s["id"] for s in data["sources"]}, {"a", "b"})
        self.assertIn("固定输入条件", data["markdown"])
        self.assertIn("2.91", data["markdown"])
        self.assertNotIn("98.88", data["markdown"])
        self.assertNotIn("错误假设", data["markdown"])

    def test_gaps_does_not_substitute_an_unrelated_dataset_version(self):
        self.performance_papers()
        result = self.generate("gaps", topic="MIntRec2.1 性能提升", dimensions=["实验结果"])
        self.assertEqual(result.status_code, 422)
        self.assertIn("已读取所选文献", result.json()["detail"])

    def test_gaps_rejected_evidence_uses_verified_body_quotes(self):
        self.items = lambda refs: [dict(text="捏造的数据", evidence=[dict(number=999, quote="invalid")])]
        result = self.generate("gaps").json()
        self.assertIn("相关原文摘录", result["markdown"])
        self.assertIn("65%", result["markdown"])
        self.assertNotIn("捏造", result["markdown"])

    def test_parameter_rejection_keeps_originals_and_only_retries_when_requested(self):
        self.performance_papers()
        response = httpx.Response(400, request=httpx.Request("POST", "https://example.test/chat/completions"))
        self.completion.side_effect = BadRequestError("private-error", response=response, body={})
        result = self.generate("gaps", topic="MIntRec2.0 性能提升").json()
        self.assertEqual(self.completion.call_count, 1)
        self.assertTrue(result["compatible_retry"])
        self.assertIn("HTTP 400", result["warnings"][0])
        self.assertNotIn("private-error", str(result))
        self.assertIn("60.82%", result["markdown"])
        self.completion.side_effect = self._complete
        self.items = lambda refs: [dict(text="F1 提升 2.91 点。", idea="复核差异", experiment="比较基线",
                                       evidence=[refs["b"]])]
        result = self.generate("gaps", topic="MIntRec2.0 性能提升", compatible=True).json()
        self.assertEqual(set(self.completion.call_args.kwargs), {"model", "messages"})
        self.assertIn("复核差异", result["markdown"])
        self.assertFalse(result["compatible_retry"])

    def test_model_404_is_not_a_missing_paper_or_workbench_endpoint(self):
        response = httpx.Response(404, request=httpx.Request("POST", "https://example.test/chat/completions"))
        self.completion.side_effect = NotFoundError("private-error", response=response, body={})
        result = self.generate("gaps")
        self.assertEqual(result.status_code, 200)
        self.assertIn("模型接口返回 HTTP 404", result.json()["warnings"][0])
        self.assertNotIn("private-error", result.text)
        self.assertFalse(result.json()["compatible_retry"])
        self.assertEqual(self.completion.call_count, 1)

    def test_no_model_and_no_vectors_use_literal_body_quotes_and_mark_fallback(self):
        self.collection.query.side_effect = OSError("vector backend down")
        self.factory.side_effect = HTTPException(status_code=503)
        result = self.generate().json()
        self.assertIn("中文导读", "".join(result["warnings"]))
        self.assertNotIn("Our method", result["markdown"])
        self.assertEqual(result["sources"][0]["excerpt"], self.text["b"])
        self.assertIn("65%", result["markdown"])
        self.assertNotIn("user actions", result["markdown"])
        self.assertTrue(result["warnings"])
        self.assertEqual(self.collection.query.call_count, 1)
        self.assertEqual(len(result["sources"]), 2)

    def test_window_centers_late_experimental_evidence(self):
        article = "Research background. " * 100 + self.text["a"] + " Discussion." * 30
        window = _window(article, "method accuracy", 180)
        self.assertLessEqual(len(window), 180)
        self.assertIn(self.text["a"], window)
        self.assertIn(window, article)
        self.assertFalse(_window("This network is large.", "future work", 180, require_match=True))

    def test_minimal_request_and_server_side_sentence_citations(self):
        self.items = lambda refs: [
            dict(paper=1, dimension="研究方法", text="准确率为 65%。",
                 evidence=[dict(number=refs["b"]["number"], sentence=2)]),
            dict(paper=2, dimension="研究方法", text="无效原句编号",
                 evidence=[dict(number=refs["a"]["number"], sentence=9)]),
        ]
        result = self.generate().json()
        self.assertEqual(set(self.completion.call_args.kwargs), {"model", "messages"})
        self.assertIn("简体中文", self.completion.call_args.kwargs["messages"][0]["content"])
        self.assertEqual(self.completion.call_count, 1)
        self.assertEqual(result["sources"][0]["excerpt"], self.text["b"])
        self.assertEqual(result["sources"][0]["rects"], [[0, .2, 1, .3]])
        self.assertNotIn("无效原句编号", result["markdown"])

    def test_grounded_english_model_fields_are_localized_without_another_call(self):
        self.items = lambda refs: [dict(text="Accuracy was 65%.", idea="Repeat independently.",
                                        experiment="Compare against the baseline.", evidence=[refs["b"]])]
        translations = {"Accuracy was 65%.": "准确率为 65%。", "Repeat independently.": "独立复现。",
                        "Compare against the baseline.": "与基线比较。"}
        with patch("research_synthesis.translate", side_effect=translations.get):
            result = self.generate("gaps").json()
        self.assertIn("独立复现", result["markdown"])
        self.assertIn("与基线比较", result["markdown"])
        self.assertNotIn("Accuracy was", result["markdown"])
        self.assertEqual(result["sources"][0]["excerpt"], self.text["b"])
        self.assertEqual(self.completion.call_count, 1)

    def test_local_reading_preserves_metrics_and_rejects_wrong_translation(self):
        with patch("local_translation._decode", return_value="准确率 75%。"):
            self.assertFalse(translate("Accuracy was 65%."))
        with patch("local_translation._decode", return_value=""):
            text = describe("OnSet2.0,themodelachievesanACCof60.82%andanF1of53.86%,"
                            "outperformingthepreviousbestby2.17%and1.59%,respectively.", "实验结果", "Set2.0")
            self.assertIn("60.82%", text)
            self.assertIn("分别提升 2.17% 和 1.59%", text)
            self.assertNotIn("百分点", text)
            self.assertIn("查看原句", describe("This is an unknown statement.", "研究方法", ""))
            split = describe("Set2.0 contains 9,304 samples annotated with 30 categories. It is divided into "
                             "6,165, 1,106, and 2,033 samples for training, validation, and testing.", "数据集", "Set2.0")
            self.assertIn("6,165、1,106 和 2,033", split)

    def test_400_explains_length_without_disclosing_provider_body(self):
        response = httpx.Response(400, request=httpx.Request("POST", "https://example.test/chat/completions"))
        self.completion.side_effect = BadRequestError("failed", response=response,
                                                     body={"code": "context_length_exceeded", "message": "private"})
        result = self.generate("review").json()
        self.assertIn("长度限制", result["warnings"][0])
        self.assertNotIn("private", str(result))
        self.assertEqual(self.completion.call_count, 1)

    def test_cross_page_performance_keeps_both_source_positions(self):
        hits = [dict(id="a", chunk_id="a1", page_index=5, section_heading="MainResults",
                     excerpt="On Set2.0, the proposed method outperforms the\n44889"),
                dict(id="a", chunk_id="a2", page_index=6, section_heading="MainResults",
                     excerpt="Table3: Ablation on Set2.0.\nprevious best by 2.28 percentage points on ACC, "
                             "2.91 points on F1, and 2.34 points on WF1.")]
        spans = _local_spans(hits, "实验结果", "Set2.0 性能提升")
        self.assertEqual([s["page_index"] for s in spans], [5, 6])
        reading = describe(" ".join(s["excerpt"] for s in spans), "实验结果", "Set2.0")
        self.assertIn("提升 2.28 个百分点", reading)
        self.assertIn("提升 2.91 点", reading)
        self.assertNotIn("2.91 个百分点", reading)
        self.assertNotIn("44889", reading)

    def test_invalid_generation_never_surfaces_unverified_claims(self):
        self.items = lambda refs: [
            {"section": "结果", "text": "无法证明的研究论断", "evidence": [{"number": 100, "quote": "invalid quote"}]},
        ]
        result = self.generate("review").json()
        self.assertIn("相关原文摘录", result["markdown"])
        self.assertNotIn("无法证明", result["markdown"])
        self.assertEqual(len(result["sources"]), 2)

    def test_bad_scope_is_rejected_before_model_call(self):
        self.assertEqual(self.generate(document_ids=["b", "b"]).status_code, 422)
        self.assertEqual(self.generate(document_ids=["missing"]).status_code, 404)
        self.assertEqual(self.generate(document_ids=["unindexed"]).status_code, 409)
        self.assertEqual(self.generate(dimensions=[" "]).status_code, 422)
        self.factory.assert_not_called()

    def test_workbench_only_uses_explicit_configured_model(self):
        provider = SimpleNamespace(id="ollama:test", model="test", configured=True, label="本地模型")
        with patch("research_synthesis.all_specs", return_value=[provider]), \
                patch("research_synthesis.client_for", return_value=self.factory.return_value) as create:
            self.assertEqual(self.generate(model_id="missing").status_code, 503)
            create.assert_not_called()
            result = self.generate(model_id=provider.id)
            self.assertEqual(result.json()["model_label"], "本地模型")
            create.assert_called_once_with(provider, timeout=150.0)
            self.assertEqual(self.completion.call_args.kwargs["model"], "test")
            self.assertEqual(self.completion.call_count, 1)
            self.factory.assert_not_called()

    def test_explicit_local_route_never_calls_configured_model(self):
        self.performance_papers()
        for mode in ("compare", "review", "gaps"):
            data = dict(document_ids=["b", "a"], dimensions=["实验结果"], mode=mode, topic="MIntRec2.0 性能提升")
            result = self.client.post("/api/research/local-synthesis", json=data).json()
            self.assertEqual(result["generation"], "local")
            self.assertIn("60.82%", result["markdown"])
            self.assertIn("2.91", result["markdown"])
            self.assertNotIn("the model", result["markdown"])
            self.assertFalse(result["compatible_retry"])
            self.assertFalse(result["warnings"])
        self.factory.assert_not_called()

    def test_logit_direction_is_not_translated_as_sign_in_or_opposite(self):
        with patch("local_translation.translate", return_value="学习校正项。") as translator:
            value = describe("We learn a correction decomposed orthogonally against the text-logit direction.",
                             "研究方法", "")
        self.assertIn("正交分解", value)
        self.assertIn("文本 logit", value)
        self.assertNotIn("logit", translator.call_args.args[0])

    def test_compact_request_preserves_verified_model_on_all_endpoints(self):
        from research_synthesis import SynthesisRequest, synthesize
        data = SynthesisRequest(document_ids=["b", "a"], dimensions=["研究方法"], mode="compare", compatible=True)
        search = KnowledgeSearchService(SimpleNamespace(store=self.store, index_lock=RLock(), collection=self.collection))
        for endpoint in ["https://api.deepseek.com", "https://custom.example/v1"]:
            with patch.dict(os.environ, {"DEEPSEEK_BASE_URL": endpoint}):
                synthesize(data, search, self.factory, "deepseek-flash")
                self.assertEqual(self.completion.call_args.kwargs["model"], "deepseek-flash")
        self.assertEqual(self.completion.call_count, 2)

    def test_export_preserves_edited_text_table_and_page_citations(self):
        payload = {"title": "我的综述", "markdown": "## 已编辑\n\n|维度|文献 A|\n|---|---|\n|方法|改写 [1](#evidence-1)|",
                   "sources": [{"filename": "a.pdf", "page_index": 1, "excerpt": self.text["a"], "citation_number": 1}]}
        path = "/api/research/export"
        md = self.client.post(path, json={**payload, "format": "md"})
        self.assertIn(payload["markdown"], md.text)
        self.assertIn('id="evidence-1"', md.text)
        exported = self.client.post(path, json={**payload, "format": "docx"})
        doc = Document(io.BytesIO(exported.content))
        self.assertEqual(doc.tables[0].cell(1, 1).text, "改写 [1]")
        self.assertIn("a.pdf，第 2 页", doc.paragraphs[-1].text)
        self.assertEqual(self.client.post(path, json={**payload, "sources": [], "format": "md"}).status_code, 422)
