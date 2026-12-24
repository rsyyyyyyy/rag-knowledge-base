import tempfile
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from catalog import Catalog
from child_search import ChildIndex, prepare_fts
from hierarchy import install
from ingest_store import IngestStore
from knowledge_search import KnowledgeScope, KnowledgeSearchService


class MemoryVectors:
    def __init__(self):
        self.rows = {}

    def get(self, where=None, include=None):
        return {"ids": [k for k, m in self.rows.items() if not where or m["doc_id"] == where["doc_id"]]}

    def upsert(self, ids, documents, embeddings, metadatas):
        self.rows.update(zip(ids, metadatas, strict=True))

    def delete(self, ids):
        for key in ids:
            del self.rows[key]

    def query(self, query_embeddings, n_results, where, include):
        allowed = where["index_generation"]["$in"]
        ids = [k for k, m in self.rows.items() if m["index_generation"] in allowed][:n_results]
        return {"ids": [ids], "distances": [[0.1] * len(ids)]}


class Embedding:
    def __call__(self, texts):
        return [[1., 0.] for _ in texts]

    embed_query = __call__


class ChildSearchTest(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.pdf"
        self.path.write_bytes(b"pdf")
        self.catalog = Catalog(self.path.parent)
        self.catalog.initialize()
        self.catalog.save("documents", [{"id": k, "metadata": {"filename": k+".pdf", "folder_id": k}}
                                        for k in ["one", "two"]])
        self.store = IngestStore(self.catalog)
        self.store.initialize()
        self.publish("one", "g1", "Alpha")
        with self.store.transaction() as db:
            install(db)
            prepare_fts(db)
        self.publish("two", "g2", "Beta")
        self.index = ChildIndex(self.catalog, MemoryVectors(), Embedding())
        self.index.sync()
        self.service = KnowledgeSearchService(SimpleNamespace(
            store=self.store, child_index=self.index, index_lock=RLock()))
        self.scope = KnowledgeScope(document_ids=["one"])

    def publish(self, doc, generation, term):
        rows = [
            (generation+str(i), text, {"page_index": i, "section_heading": "1 Evaluation",
              "filename": doc+".pdf", "chunk_index": i, "version_id": generation})
            for i, text in enumerate(["First page context.", term+" agreement reached 89.1 percent."])]
        self.store.adopt_legacy(doc, generation, self.path, generation, rows, False)

    def test_translated_query_for_both_lanes_and_page_selection(self):
        self.index.translate = lambda q: "Alpha"
        with patch.object(self.index, "_vector", wraps=self.index._vector) as vector:
            hit, = self.service.search_children("中文问题", self.scope)
            self.assertEqual(vector.call_args.args[0], "Alpha")
        self.assertEqual(hit["retrieval_query"], "Alpha")
        self.assertEqual(hit["rank_signals"], {"lexical": 1, "vector": 1})
        self.assertEqual(self.service.search("中文问题", self.scope, 1)[0]["id"], "g11")
        self.index.translate = lambda q: "missing"
        self.assertTrue(self.service.search_children("Alpha 中文", self.scope, mode="bm25"))

    def test_translation_failure_preserves_original(self):
        def offline(q):
            raise RuntimeError("offline")
        self.index.translate = offline
        with self.assertLogs("child_search", level="WARNING"):
            hit, = self.service.search_children("Alpha 中文", self.scope, mode="bm25")
        self.assertEqual(hit["retrieval_query"], "Alpha 中文")

    def test_english_passthrough_and_cached_local_translation(self):
        from english_retrieval import translate_query
        translate_query.cache_clear()
        self.addCleanup(translate_query.cache_clear)
        with patch("english_retrieval.translation_model") as model:
            self.assertEqual(translate_query("What is RAG?"), "What is RAG?")
            model.assert_not_called()
            translator = SimpleNamespace(translate_batch=lambda batch, **kw: [
                SimpleNamespace(hypotheses=[batch[0]])])
            source = SimpleNamespace(encode=lambda text, out_type: ["query"])
            target = SimpleNamespace(decode=lambda words: "English query" if words[-1] == "</s>" else "")
            model.return_value = translator, source, target
            for _ in range(2):
                self.assertIn("RAG", translate_query("什么是RAG"))
            model.assert_called_once()

    def test_scoped_rrf_and_cross_page_sources(self):
        hit, = self.service.search_children("Alpha", self.scope)
        self.assertEqual(hit["rank_signals"], {"lexical": 1, "vector": 1})
        self.assertAlmostEqual(hit["fusion_score"], 2 / 61)
        self.assertEqual([s["page_index"] for s in hit["spans"]], [0, 1])
        self.assertEqual(self.service.search_children("Beta", self.scope, mode="bm25"), [])
        self.assertEqual(self.service.search_children("Alpha", KnowledgeScope(document_ids=[])), [])
        restricted = KnowledgeScope(document_ids=["one"], folder_ids=["two"])
        self.assertEqual(self.service.search_children("Alpha", restricted), [])
        result = self.service.search("Alpha", self.scope, 2)
        self.assertEqual([r["id"] for r in result], ["g11", "g10"])
        self.assertEqual(result[0]["child_id"], hit["child_id"])
        self.assertEqual(self.index.sync()["embedded"], 0)

    def test_bm25_without_vectors_and_hybrid_recovery(self):
        with patch.object(self.index, "_vector", side_effect=RuntimeError("offline")) as vector:
            hits = self.service.search_children("Alpha", self.scope, mode="bm25")
            vector.assert_not_called()
            self.assertEqual(hits[0]["rank_signals"], {"lexical": 1})
            with self.assertLogs("child_search", level="WARNING"):
                recovered = self.service.search_children("Alpha", self.scope)
            self.assertEqual(hits[0]["child_id"], recovered[0]["child_id"])
            with self.assertRaises(RuntimeError):
                self.service.search_children("Alpha", self.scope, mode="vector")

    def test_rerank_before_cutoff_and_keep_sources(self):
        scope = KnowledgeScope()
        self.index.translate = lambda q: "Alpha"
        def score(query, hits):
            self.assertEqual(query, "Alpha")
            return [float(h["document_id"] == "two") for h in hits]
        self.index.rerank = score
        hit, = self.service.search_children("中文问题", scope, 1)
        self.assertEqual((hit["document_id"], hit["rrf_rank"], hit["rerank_score"]), ("two", 2, 1.0))
        self.assertEqual(hit["spans"][0]["chunk_id"], "g20")
        self.assertEqual(self.service.search("Alpha", scope, 1)[0]["doc_id"], "two")
        self.assertEqual(self.service.search_children("Alpha", self.scope, 1)[0]["document_id"], "one")
        for lane in ("bm25", "vector"):
            self.assertNotIn("rerank_score", self.service.search_children("Alpha", scope, 1, lane)[0])
        active = self.service._active(self.service._documents(scope))
        self.assertEqual(self.index.search("Alpha", active, 1, use_rerank=False)[0]["document_id"], "one")

    def test_rerank_failure_and_ties_keep_rrf(self):
        def fail(*args):
            raise RuntimeError("offline")
        for scorer in (fail, lambda *_: [1], lambda *_: [1, float("nan")]):
            self.index.rerank = scorer
            with self.assertLogs("child_search", level="WARNING"):
                hit, = self.service.search_children("Alpha", KnowledgeScope(), 1)
            self.assertNotIn("rerank_score", hit)
            self.assertEqual(hit["document_id"], "one")
        self.index.rerank = lambda *_: [1, 1]
        self.assertEqual(self.service.search_children("Alpha", KnowledgeScope(), 1)[0]["rrf_rank"], 1)

    def test_upgrade_rebuilds_terms_once(self):
        from hierarchy import VERSION
        with self.store.transaction() as db:
            db.execute("UPDATE hierarchy_versions SET version='hierarchy-v1'")
            db.execute("UPDATE child_fts SET body='obsolete'")
            install(db)
            self.assertEqual(db.execute("SELECT DISTINCT version FROM hierarchy_versions").fetchall(),
                             [(VERSION,)])
            self.assertEqual(db.execute("SELECT count(*) FROM child_fts WHERE body='obsolete'").fetchone()[0], 0)
            install(db)
            children = db.execute("SELECT count(*) FROM reading_blocks WHERE parent_block_id IS NOT NULL").fetchone()[0]
            self.assertEqual(db.execute("SELECT count(*) FROM child_fts").fetchone()[0], children)
        self.assertTrue(self.service.search_children("Alpha", self.scope, mode="bm25"))

    def test_replacement_cleanup_and_restart(self):
        self.publish("one", "g3", "Gamma")
        self.assertEqual(self.service.search_children("Alpha", self.scope, mode="bm25"), [])
        self.assertEqual(self.service.search_children("Alpha", self.scope, mode="vector"), [])
        self.assertEqual(len(self.service.search_children("Gamma", self.scope, mode="bm25")), 1)
        self.assertEqual(self.index.sync("one"), {"active": 1, "embedded": 1, "removed": 1})
        self.store.remove(["one"])
        self.assertEqual(self.index.sync("one")["removed"], 1)
        with self.catalog.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM child_fts").fetchone()[0], 1)
