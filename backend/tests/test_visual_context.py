"""Exercise visual context against isolated versioned SQLite passages without embeddings."""
import tempfile
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest import TestCase

from catalog import Catalog
from ingest_store import IngestStore
from knowledge_search import KnowledgeSearchService
from visual_context import related_sources


class VisualContextTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.pdf = root / "test.pdf"
        self.pdf.write_bytes(b"fixture")
        catalog = Catalog(root)
        catalog.initialize()
        catalog.save("documents", [{"id": k, "metadata": {"filename": k + ".pdf"}} for k in ["a", "b"]])
        self.store = IngestStore(catalog)
        self.store.initialize()
        self.search = KnowledgeSearchService(SimpleNamespace(store=self.store, index_lock=RLock()))
        self.request = SimpleNamespace(question="给我解释一下左下角inconsistency modeling module部分的实现原理",
                                       page_index=3, version_id="version1", kind="figure",
                                       region_label="Figure 2: Overall architecture", rect=(.1, .1, .9, .4))

    def index(self, doc_id, rows):
        records = [(doc_id + str(i), text, {
            "chunk_index": i, "page_index": page, "section_heading": heading,
            "version_id": "version1", "rects_json": "[[0.1,0.2,0.8,0.3]]" if inside else "[[0.1,0.5,0.8,0.6]]",
        }) for i, (page, heading, text, inside) in enumerate(rows)]
        self.store.adopt_legacy(doc_id, "version1", self.pdf, "gen-" + doc_id, records, False)

    def test_glued_words_nearby_method_and_pinned_geometry(self):
        heading = "3.5 InconsistencyPerceptionMechanism"
        self.index("a", [
            (0, "Abstract", "Weintroduceinconsistencymodeling.", False),
            (3, "Figure2", "Inconsistency Modeling Module", True),
            (3, heading, "Thereasoningpathwaymodelsinconsi-\nstencybasedonconflict.", False),
            (4, heading, "Finally,weuseaSigmoidgateforconfidence.", False),
            (6, "References", "Inconsistency perception and modeling.", False),
        ])
        self.index("b", [(3, heading, "Inconsistency modeling module from a different paper.", False)])
        sources = related_sources(self.search, "a", self.request)
        self.assertEqual([s["chunk_id"] for s in sources[:2]], ["a2", "a3"])
        self.assertNotIn("a1", [s["chunk_id"] for s in sources])
        self.assertNotIn("a4", [s["chunk_id"] for s in sources])
        self.assertTrue(all(s["id"] == "a" and s["version_id"] == "version1" for s in sources))
        self.assertEqual(sources[0]["rects"], [[.1, .5, .8, .6]])
        self.assertNotIn("citation_number", sources[0])
        self.request.version_id = "stale"
        self.assertEqual(related_sources(self.search, "a", self.request), [])

    def test_table_reference_across_pages_without_similarly_numbered_table(self):
        self.index("a", [
            (3, "Results", "AspreviouslyshowninTable20,therewasnoeffect.", False),
            (4, "Results", "Table2comparestheperformanceofbothsystems.", False),
        ])
        self.request.kind = "table"
        self.request.region_label = "Table 2"
        self.request.question = "这张表怎么看"
        self.assertEqual([s["chunk_id"] for s in related_sources(self.search, "a", self.request)], ["a1"])

    def test_equation_tag_takes_priority_over_function_arguments(self):
        from visual_context import _reference
        ref = _reference("formula", "x = f(2) + y (A.3b)", "解释这个公式")
        self.assertTrue(ref.search("Eq. (A.3b)"))
        self.assertFalse(ref.search("Equation (2)"))
        self.assertFalse(ref.search("Eq. (A.3b1)"))
        self.assertFalse(_reference("formula", "z = f(2) (3)", "").search("Eq. 3b"))

    def test_formula_explanations_bounded_and_deduplicated(self):
        self.index("a", [(3, "Method", "where x denotes the input parameter.", False)] * 2
                   + [(4, "Method", f"Equation (13) describes experiment number {n}.", False) for n in range(7)])
        self.request.kind = "formula"
        self.request.region_label = "y=3x (13)"
        self.request.question = "解释这个公式"
        sources = related_sources(self.search, "a", self.request)
        self.assertEqual(len(sources), 5)
        self.assertEqual(len({s["excerpt"] for s in sources}), 5)
        self.assertTrue(any("denotes" in s["excerpt"] for s in sources))
        self.assertTrue(any("Equation (13)" in s["excerpt"] for s in sources))
