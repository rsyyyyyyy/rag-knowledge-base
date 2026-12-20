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
