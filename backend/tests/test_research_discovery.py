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
