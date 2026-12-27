import json
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_entities import extract_entities


class GraphEntitiesTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = sqlite3.connect(temp.name + "/graph.sqlite")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE indexed_chunks(id TEXT, generation TEXT, content TEXT, metadata TEXT)")
        self.papers = []
        self.versions = {}

    def add(self, key, *chunks, version="1", authors=(), wrong_version=False):
        generation = key + ":" + version
        if key not in self.versions:
            self.papers.append({"id": key, "filename": key + ".pdf", "authors": authors})
        self.versions[key] = version, generation
        for index, text in enumerate(chunks):
            metadata = {"version_id": "obsolete" if wrong_version else version, "page_index": index,
                        "rects_json": "[[0.1, 0.2, 0.6, 0.3]]"}
            self.db.execute("INSERT INTO indexed_chunks VALUES (?, ?, ?, ?)",
                            (generation + "/" + str(index), generation, text, json.dumps(metadata)))

    def graph(self, papers=None):
        nodes, edges = extract_entities(self.db, self.papers if papers is None else papers, self.versions)
        labels = {n["id"]: n["label"] for n in nodes}
        self.assertEqual(len(nodes), len(labels))
        self.assertEqual(len({e["id"] for e in edges}), len(edges))
        return {(e["source"], labels[e["target"]]): e for e in edges}

    def test_normalize_dataset_spelling_but_keep_different_releases_and_proofs(self):
        self.add("a", "We discuss MIntRec2.0.", "Table1:MainresultsonMIntRec2.0andIEMOCAP-DA.")
        self.add("b", "我们在 MIntRec 2.0 上开展实验。MIntRec 也曾被提及。")
        self.add("c", "Main results on MIntRec2.0-OOD.", "Previous work uses MIntRec2.1.")
        graph = self.graph()
        evidence = graph["a", "MIntRec 2.0"]
        self.assertEqual(evidence["kind"], "uses")
        self.assertEqual(evidence["proof"]["page_index"], 1)
        self.assertIn("Table1", evidence["proof"]["excerpt"])
        self.assertTrue(evidence["proof"]["rects"])
        self.assertEqual(evidence["target"], graph["b", "MIntRec 2.0"]["target"])
        self.assertEqual(graph["b", "MIntRec 2.0"]["kind"], "uses")
        self.assertEqual(graph["b", "MIntRec"]["kind"], "mentions")
        self.assertEqual(graph["c", "MIntRec 2.0-OOD"]["kind"], "uses")
        self.assertEqual(graph["c", "MIntRec 2.1"]["kind"], "mentions")
        self.assertNotIn(("c", "MIntRec 2.0"), graph)
        self.assertNotIn(("a", "MIntRec"), graph)
        self.assertNotIn(("a", "IEMOCAP"), graph)

    def test_uppercase_heading_connectors_are_not_benchmarks(self):
        self.add("survey", "A LARGE-SCALE BENCHMARK\nDATASET FOR TERRAIN PREDICTION",
                 "THE DATASET IS AVAILABLE.", "We evaluate on the TERRAIN-24 dataset.")
        graph = self.graph()
        for label in ("THE", "FOR", "IS", "LARGE-SCALE", "BENCHMARK", "DATASET"):
            self.assertNotIn(("survey", label), graph)
        self.assertIn(("survey", "TERRAIN-24"), graph)

    def test_methods_topics_metrics_and_problems(self):
        self.add("a", "MultimodalIntentRecognition is our task.", "We compared our method with MAG-BERT.",
                 "我们采用对比学习缓解模态不一致。", "We report the metrics ACC, F1 and WF1.",
                 authors=["Alice Brown", "Alice Brown"])
        graph = self.graph()
        for label, expected in (("MAG-BERT", "compares"), ("对比学习", "uses"), ("模态不一致", "addresses"),
                                ("多模态意图识别", "studies"), ("ACC", "measures"), ("F1", "measures"),
                                ("WF1", "measures"), ("Alice Brown", "authored")):
            self.assertEqual(graph["a", label]["kind"], expected)
            if expected != "authored":
                self.assertIn("proof", graph["a", label])

    def test_reject_negative_claims_references_and_mismatched_versions(self):
        self.add("a", "We did not use MIntRec 2.0.", "本文未使用 MNIST 数据集。", "References", "We use CIFAR-10.")
        self.add("b", "We use ImageNet in experiments.", wrong_version=True)
        self.add("c", "We evaluate on the FloraSet dataset.")
        graph = self.graph()
        self.assertEqual(graph["a", "MIntRec 2.0"]["kind"], "mentions")
        self.assertEqual(graph["a", "MNIST"]["kind"], "mentions")
        self.assertEqual(graph["c", "FloraSet"]["kind"], "uses")
        self.assertNotIn(("a", "CIFAR-10"), graph)
        self.assertNotIn(("b", "ImageNet"), graph)

    def test_cache_snapshot_scope_and_version_change(self):
        self.add("a", "We use the MNIST dataset.")
        self.add("b", "We use CIFAR-100 for image classification.")
        before = self.graph()
        before["a", "MNIST"]["proof"]["excerpt"] = "altered copy"
        with patch("graph_entities._paper_entities", side_effect=AssertionError("unexpected cache miss")):
            self.assertEqual(self.graph([]), {})
            subset = self.graph(self.papers[:1])
        self.assertNotIn(("b", "CIFAR-100"), subset)
        self.assertIn("MNIST", subset["a", "MNIST"]["proof"]["excerpt"])
        self.add("a", "We evaluate on LibriSpeech.", version="2")
        after = self.graph()
        self.assertNotIn(("a", "MNIST"), after)
        self.assertEqual(after["a", "LibriSpeech"]["proof"]["version_id"], "2")

    def test_opening_problems_need_no_name_match_and_keep_precise_evidence(self):
        self.add("one", "Abstract\nExisting methods assign equivalent roles even though text alone carries "
                 "most of the predictive signal and nonver-\nbal cues that complement text repeat it.",
                 "Previous work discusses modality imbalance.")
        self.add("two", "Mitigating Multimodal Inconsistency",
                 "Existing methods face challenges modeling multimodal con- ]\nflicts, leading to semantic cancellation.")
        self.add("three", "We explicitly model the intra-modal temporal dynamics "
                 "and inter-modal heterogeneous dependencies.")
        self.add("four", "A timing predictor balances the value of assis-\ntance with the cost of interruption.",
                 "A central challenge emerges: when should they step in to help?")
        graph = self.graph()
        self.assertEqual(len([e for e in graph.values() if e["kind"] == "addresses"]), 4)
        for key, issue in (("one", "模态不平衡"), ("two", "模态不一致"),
                           ("three", "时序变化与跨模态依赖"), ("four", "主动辅助时机")):
            link = graph[key, issue]
            self.assertEqual(link["kind"], "addresses")
            self.assertIn("如何", link["question"])
            proof = link["proof"]
            self.assertEqual(proof["id"], key)
            self.assertEqual(proof["page_index"], int(key == "two"))
            text = self.db.execute("SELECT content FROM indexed_chunks WHERE id=?", (proof["chunk_id"],)).fetchone()[0]
            self.assertEqual(text[proof["excerpt_start"]:proof["excerpt_end"]], proof["excerpt"])

    def test_metric_descriptions_explain_what_is_measured(self):
        batches = [
            ("accuracy", "precision", "recall", "F1", "WF1"),
            ("AUC", "AUROC", "RMSE", "MAE"),
            ("IoU", "mAP", "WER", "BLEU", "ROUGE-L"),
            ("准确率", "精确率", "召回率"),
        ]
        for i, names in enumerate(batches):
            self.add(str(i), "We report the evaluation metrics " + ", ".join(names) + ".")
        nodes, edges = extract_entities(self.db, self.papers, self.versions)
        descriptions = {n["label"]: n["description"] for n in nodes if n["kind"] == "metric"}
        self.assertEqual(len(descriptions), 14)
        self.assertEqual(len(set(descriptions.values())), 14)
        self.assertTrue(all("实验评价指标" not in s and len(s) <= 48 for s in descriptions.values()))
        self.assertIn("实际属于某类", descriptions["Recall"])
        self.assertIn("预测为某类", descriptions["Precision"])
        self.assertIn("全部样本", descriptions["ACC"])
        self.assertIn("调和平均", descriptions["F1"])
        self.assertIn("加权", descriptions["WF1"])
        self.assertIn("交集", descriptions["IoU"])
        self.assertEqual(len([e for e in edges if e["kind"] == "measures"]), 17)

    @patch("graph_problems.translate")
    def test_general_questions_objectives_and_unsupported_mentions(self, translate):
        translate.side_effect = lambda s: "传感器失灵如何影响长期预测?" if "sensor" in s else "降雨如何改变季节性河流流量。"
        self.add("rq", "RQ1: How do sensor failures affect long-term forecasts?")
        self.add("goal", "摘要\n本文旨在提高低照度场景中行人检测的精度。")
        self.add("goal2", "We investigate how rainfall changes seasonal river flow.")
        self.add("aside", "Prior work addresses data scarcity. We do not address missing modalities.",
                 "未来工作将尝试解决类别不平衡。", "References", "We investigate how markets change.")
        self.add("background", "1 Introduction\nTechnical report.", "2 Related Work\nWe study traffic forecasting.")
        self.add("wrong", "We study cross-language query expansion.", wrong_version=True)
        self.add("empty", "The manuscript merely mentions modality imbalance.")
        self.add("unknown", "A technical paper about turbines.")
        graph = self.graph()
        issues = {p: e for (p, _), e in graph.items() if e["kind"] == "addresses"}
        self.assertEqual(set(issues), {"rq", "goal", "goal2"})
        self.assertEqual(issues["rq"]["question_origin"], "explicit")
        self.assertIn("行人检测", issues["goal"]["question"])
        self.assertEqual(issues["goal2"]["question"], "降雨如何改变季节性河流流量？")
        self.assertIn("rainfall", issues["goal2"]["proof"]["excerpt"])
        self.assertEqual(issues["rq"]["question"], "传感器失灵如何影响长期预测？")
        self.assertTrue(issues["rq"]["proof"]["excerpt"].startswith("RQ1: How"))
        self.assertTrue(all(len(label) <= 20 for (_, label), e in graph.items() if e["kind"] == "addresses"))
        self.assertEqual(graph["empty", "模态不平衡"]["kind"], "mentions")
        self.assertEqual(graph["aside", "模态缺失"]["kind"], "mentions")

    @patch("graph_problems.translate", return_value="")
    def test_problem_evidence_and_display_are_independent_of_filenames_and_translation(self, translate):
        samples = {
            "跨模态关联与非语言语义": "Existingmethods ignore correlations among different modali- 2\nties "
                               "and overlook semantic features from nonverbal modalities.",
            "细粒度语义关系推理": "Existing models exhibit limitations in modality-level reliance, constraining "
                           "relational reasoning over fine-grained semantics for complex intent understanding.",
            "纯文本基准的局限": "Existing ]I\nintent recognition methods have limitations using multi- A\nmodal "
                         "information due to benchmark datasets\n.\nwith only text information.",
            "多轮对话中的范围外意图": "Existing intent benchmark datasets are limited in scale and suffer from "
                                "difficulties in handling out-\nof-scope samples in multi-turn conversations.",
        }
        for i, quote in enumerate(samples.values()):
            self.add(str(i), quote, "In this paper we aim to address these issues.")
        graph = self.graph()
        for i, (label, quote) in enumerate(samples.items()):
            edge = graph[str(i), label]
            self.assertIn("如何", edge["question"])
            self.assertEqual(edge["proof"]["excerpt"], quote)
        translate.assert_not_called()

    @patch("graph_problems.translate", return_value="")
    def test_untranslated_english_never_replaces_verified_chinese(self, translate):
        quote = "We study the effect of water temperature on the stability of the structure."
        self.add("x", quote)
        self.assertFalse(any(e["kind"] == "addresses" for e in self.graph().values()))
        source = dict(id="x", chunk_id="x:1/0", document_version_id="1", excerpt=quote)
        note = dict(kind="problem", text="水温如何影响结构稳定性？", proof=source)
        nodes, edges = extract_entities(self.db, self.papers, self.versions, {"x": [note]})
        self.assertEqual(edges[0]["question"], note["text"])
        self.assertEqual(nodes[0]["description"], note["text"])
        self.assertEqual(edges[0]["proof"]["excerpt"], quote)

    def test_auxiliary_topics_do_not_become_research_directions_in_abstract(self):
        self.add("test", "We focus on multimodal intent recognition.",
                 "We use speech recognition to obtain transcripts.",
                 "We mention object detection as an example.")
        graph = self.graph()
        self.assertEqual(graph["test", "多模态意图识别"]["kind"], "studies")
        self.assertEqual(graph["test", "语音识别"]["kind"], "mentions")
        self.assertEqual(graph["test", "目标检测"]["kind"], "mentions")

    def test_background_is_not_a_task_and_new_fields_need_title_confirmation(self):
        self.add("test", "Numerous datasets exist in speech recognition.",
                 "We study urban stormwater management.")
        self.papers[0]["title"] = "Urban stormwater management across coastal cities"
        graph = self.graph()
        self.assertEqual(graph["test", "语音识别"]["kind"], "mentions")
        self.assertEqual(graph["test", "urban stormwater management"]["kind"], "studies")

    def test_data_roles_and_versioned_names_have_separate_evidence(self):
        self.add("test", "We use a detector pre-\ntrained on the RiverMap v1.3 dataset.",
                 "We evaluate on the RiverMap v2.0 dataset.", "We train on the IceNet 2.2 dataset.",
                 "We use the ImageNet-21K dataset for validation.")
        graph = self.graph()
        self.assertEqual(graph["test", "RiverMap v1.3"]["kind"], "pretrains")
        self.assertEqual(graph["test", "RiverMap v2.0"]["dataset_role"], "evaluation")
        self.assertEqual(graph["test", "IceNet 2.2"]["dataset_role"], "training")
        self.assertEqual(graph["test", "ImageNet-21K"]["dataset_role"], "validation")
        self.assertNotIn(("test", "ImageNet"), graph)

    def test_classification_table_retains_wp_without_promoting_arbitrary_symbols(self):
        self.add("x", "Table: ACC(↑) F1(↑) P(↑) R(↑) WF1(↑) WP(↑)")
        self.add("y", "We use WP for scheduling. P and R denote our inputs.")
        graph = self.graph()
        for metric in ("ACC", "F1", "Precision", "Recall", "WF1", "WP"):
            self.assertEqual(graph["x", metric]["kind"], "measures")
        self.assertNotIn(("y", "WP"), graph)

    def test_saved_question_rechecked_outside_generation_cache(self):
        quote = "Accurate measurements require adjustment for thermal drift."
        self.add("x", quote)
        self.assertFalse(self.graph())
        source = dict(id="x", chunk_id="x:1/0", document_version_id="1", excerpt=quote)
        note = dict(kind="problem", text="如何校正热漂移？", proof=source)
        def output():
            return extract_entities(self.db, self.papers, self.versions, {"x": [note]})[1]
        self.assertEqual(output()[0]["question"], note["text"])
        self.assertTrue(output()[0]["proof"]["rects"])
        for field, value in (("id", "other"), ("document_version_id", "2"), ("chunk_id", "old"),
                             ("excerpt", "A quote never mentioned in the manuscript.")):
            with patch.dict(source, {field: value}):
                self.assertEqual(output(), [])
        self.assertFalse(self.graph())

    def test_card_problem_only_for_active_version(self):
        quote = "Dense sampling of the entire study area is prohibitively expensive."
        self.add("x", quote)
        self.db.execute("CREATE TABLE document_profiles(doc_id, generation, version_id, updated_at, content)")
        field = {"id": "n", "facet": "research_question", "text": "如何降低采样成本？",
                 "evidence": [dict(id="x", chunk_id="x:1/0", excerpt=quote)]}
        card = {"fields": {"research_question": ["n"]}, "notes": [field]}
        self.db.execute("INSERT INTO document_profiles VALUES ('x', 'x:1', '1', 'today', ?)", (json.dumps(card),))
        link = next(iter(self.graph().values()))
        self.assertEqual(link["question_origin"], "profile")
        self.assertEqual(link["question"], field["text"])
        field.update(facet="research_problem", text="如何降低全区域密集采样的成本？")
        card.update(schema_version="paper-card-v2", fields={"research_problem": ["n"]})
        self.db.execute("UPDATE document_profiles SET content=?", (json.dumps(card),))
        link = next(iter(self.graph().values()))
        self.assertEqual(link["question_origin"], "profile")
        self.assertEqual(link["question"], field["text"])
        self.assertTrue(link["proof"]["rects"])
        self.add("x", quote, version="2")
        self.assertFalse(self.graph())
