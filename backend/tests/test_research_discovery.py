import tempfile
from pathlib import Path
from unittest import TestCase

from catalog import Catalog
from ingest_store import IngestStore
from research_discovery import DiscoveryRequest, create_discovery_router, discover


class ResearchDiscoveryTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.pdf = root / "original.pdf"
        self.pdf.write_bytes(b"test")
        self.catalog = Catalog(root)
        self.catalog.initialize()
        self.store = IngestStore(self.catalog)
        self.store.initialize()
        self.docs = []

    def add(self, key, title, *chunks, **metadata):
        self.docs.append({"id": key, "metadata": {
            "filename": key + ".pdf", "title": title, "year": "2024",
            "uploaded_at": "2025-01-01", "last_accessed_at": "2025-01-01",
            "path": "sensitive", **metadata,
        }})
        self.catalog.save("documents", self.docs)
        if chunks:
            records = [
                (f"{key}_{i}", text, {"version_id": "v1", "page_index": i, "chunk_index": i,
                                      "rects_json": "[[0.2,0.2,0.5,0.3]]"})
                for i, text in enumerate(chunks)
            ]
            self.store.adopt_legacy(key, "v1", self.pdf, "gen_" + key, records, False)

    def result(self, **kwargs):
        return discover(self.catalog, DiscoveryRequest(**kwargs))

    def test_directed_references_require_real_bibliography_and_keep_proof(self):
        self.add("a", "Robotics tasks", "The work mentions 10.1111/abc.", "References",
                 "A. Author. 2020. DOI:10.1111/abc.", "[2] Another Author. Methods of Social\nRobotics.")
        self.add("b", "Memory modelling", "See 10.1111/abc", doi="https://doi.org/10.1111/ABC")
        self.add("c", "Methods of social robotics", "Body")
        self.add("d", "Other work", "We cite 10.1111/abc here.", "References\nAppendix A\n10.1111/abc")
        data = self.result()
        edges = [e for e in data["edges"] if e["kind"] == "citation"]
        self.assertEqual([(e["from"], e["to"]) for e in edges], [("a", "b"), ("a", "c")])
        self.assertEqual(edges[0]["proof"]["page_index"], 2)
        self.assertEqual(edges[0]["proof"]["version_id"], "v1")
        self.assertEqual(edges[0]["proof"]["rects"], [(0.2, 0.2, 0.5, 0.3)])
        self.assertEqual(edges[1]["proof"]["excerpt"], "Methods of Social\nRobotics")
        self.assertNotIn("sensitive", str(data))
        self.assertEqual(len(self.result(document_ids=["a"])["edges"]), 0)

    def test_ambiguous_ids_unindexed_and_unrelated_are_excluded(self):
        self.add("a", "Blog", "参考文献\n10.1234/lab")
        self.add("b", "First copy", "xxx", doi="10.1234/lab")
        self.add("c", "Second copy", "yyy", doi="10.1234/lab")
        self.add("empty", "Not indexed")
        self.assertEqual(len(self.result()["papers"]), 3)
        self.assertFalse(any(e["kind"] == "citation" for e in self.result()["edges"]))
        self.assertEqual(self.result(document_ids=[])["papers"], [])
        self.assertEqual(create_discovery_router(self.catalog).routes[0].path, "/api/research/discovery")

    def test_read_favorite_and_manual_interests_are_independent_signals(self):
        self.add("a", "Robotics benchmarks", "robotics", authors=["J. Chen"], is_favorite=True)
        self.add("b", "Robotics feedback", "robotics", authors=["J. Chen"])
        self.add("c", "User interfaces", "user", last_accessed_at="2025-01-02")
        self.add("d", "User interface design", "user")
        self.add("e", "光量子计算实验", "光量子计算", tags=["量子计算"])
        self.assertEqual({e["kind"] for e in self.result()["edges"]}, {"topic", "author"})
        data = self.result(mode="recommendations", interests="量子计算")
        self.assertEqual((data["recent"], data["favorites"]), (1, 1))
        reasons = {item["id"]: item["reasons"] for item in data["recommendations"]}
        self.assertEqual(data["recommendations"][0]["id"], "e")
        self.assertIn("研究兴趣", reasons["e"][0])
        self.assertIn("收藏", reasons["b"][0])
        self.assertIn("最近阅读", reasons["d"][0])
        self.assertNotIn("a", reasons)
        self.assertNotIn("c", reasons)

    def test_no_implicit_reading_signal_or_cross_version_proof(self):
        self.add("a", "Smart glasses", "References", "10.5555/glasses")
        self.add("b", "Smart glasses model", "article", doi="10.5555/glasses")
        data = self.result(mode="recommendations")
        self.assertEqual(data["recommendations"], [])
        self.assertFalse(data["recent"])
        self.store.adopt_legacy("a", "v2", self.pdf, "gen_new", [
            ("a_new", "References\n10.5555/glasses", {"version_id": "v1", "chunk_index": 0})
        ], False)
        self.assertFalse(any(e["kind"] == "citation" for e in self.result()["edges"]))

    def test_shared_terms_use_verified_body_mentions_and_preserve_dataset_version(self):
        self.add("a", "First", "WeuseMIntRec2.0dataset in our experiments.")
        self.add("b", "Second", "The dataset MIntRec 2.0 was evaluated.")
        self.add("c", "Third", "The dataset MIntRec2.1 was evaluated.")
        self.add("d", "Fourth", "Other data.", "References", "MIntRec2.0 dataset paper.")
        result = self.result()
        shared = [e for e in result["edges"] if e["kind"] == "shared"]
        self.assertEqual(len(shared), 1)
        self.assertEqual(shared[0]["details"], ["MIntRec2.0"])
        self.assertEqual({s["id"] for s in shared[0]["examples"]}, {"a", "b"})
        self.assertTrue(all(s["rects"] and "MIntRec" in s["excerpt"] for s in shared[0]["examples"]))
        self.assertFalse(any(e["kind"] == "citation" for e in result["edges"]))

    def test_seed_filter_tracks_citation_direction_and_correct_page(self):
        self.add("seed", "A controller", "Design", "References\n10.1000/root", doi="10.1000/model")
        self.add("root", "Analysis of signals", "Earlier work", doi="10.1000/root")
        self.add("later", "Extension", "Study", "Setup", "References\n10.1000/model")
        self.add("unrelated", "Wildlife biology", "Birds")
        result = self.result(mode="recommendations", seed_id="seed", interests="wildlife")
        signals = {item["id"]: item["signals"][0] for item in result["recommendations"]}
        self.assertEqual(set(signals), {"root", "later"})
        self.assertEqual(signals["root"]["kind"], "foundation")
        self.assertEqual(signals["root"]["proofs"][0]["id"], "seed")
        self.assertEqual(signals["root"]["proofs"][0]["page_index"], 1)
        self.assertEqual(signals["later"]["kind"], "followup")
        self.assertEqual(signals["later"]["proofs"][0]["id"], "later")
        self.assertEqual(signals["later"]["proofs"][0]["page_index"], 2)
        self.assertEqual(self.result(mode="recommendations", seed_id="missing")["recommendations"], [])

    def test_benchmark_both_sides_need_usage_and_same_version(self):
        self.add("s", "Traffic dynamics", "We train on the MetroFlow 2.0 dataset.")
        self.add("a", "Road estimation", "We evaluate on the MetroFlow 2.0 dataset.")
        self.add("b", "Rail mobility", "Previous work mentions the MetroFlow 2.0 dataset.")
        self.add("c", "Forecasting", "We use the MetroFlow 3.0 dataset.")
        result = self.result(mode="recommendations", seed_id="s")
        benchmarks = [(p["id"], x) for p in result["recommendations"] for x in p["signals"]
                      if x["kind"] == "dataset"]
        self.assertEqual([k for k, _ in benchmarks], ["a"])
        self.assertEqual({s["id"] for s in benchmarks[0][1]["proofs"]}, {"a", "s"})
        self.assertNotIn("sensitive", str(result))

    def test_chinese_interest_uses_local_graph_and_unread_priority(self):
        self.add("seen", "Old study", "We study image segmentation.", last_accessed_at="2025-01-02")
        self.add("fresh", "Latest study", "We study image segmentation.")
        self.add("none", "Speech", "We study speech recognition.")
        results = self.result(mode="recommendations", interests="图像分割")["recommendations"]
        self.assertEqual(results[0]["id"], "fresh")
        self.assertEqual(results[0]["signals"][0]["kind"], "interest")
        self.assertEqual(results[0]["signals"][0]["proofs"][0]["id"], "fresh")
        self.assertNotIn("none", [p["id"] for p in results if any(s["kind"] == "interest" for s in p["signals"])])

    def test_duplicate_doi_and_author_only_are_not_recommended(self):
        self.add("seed", "Graph retrieval", "Text", authors=["Kai Yang"], is_favorite=True)
        self.add("namesake", "Farming", "Trees", authors=["Kai Yang"])
        self.add("a", "Transport routes", "Road traffic", doi="10.1234/routes")
        self.add("b", "Transport routes", "Road traffic", doi="10.1234/routes")
        results = self.result(mode="recommendations", interests="transport")["recommendations"]
        self.assertEqual(len(results), 1)
        self.assertIn(results[0]["id"], ("a", "b"))

    def test_specific_dataset_filter_does_not_relabel_another_shared_release(self):
        self.add("seed", "Urban forecast", "We evaluate on the MetroFlow 2.0 dataset.")
        self.add("both", "Flow evaluation", "We use the MetroFlow 2.0 dataset.",
                 "We evaluate on the MetroFlow 3.0 dataset.")
        self.add("other", "Sensor processing", "We evaluate on the MetroFlow 2.0 dataset.")
        data = self.result(mode="recommendations", seed_id="seed", interests="MetroFlow 3.0")
        for item in data["recommendations"]:
            self.assertNotIn("dataset", {s["kind"] for s in item["signals"]})
        data = self.result(mode="recommendations", seed_id="seed", interests="MetroFlow 2.0")
        hits = {item["id"] for item in data["recommendations"]
                if {"dataset", "interest"} <= {s["kind"] for s in item["signals"]}}
        self.assertEqual(hits, {"both", "other"})
