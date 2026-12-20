import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from catalog import Catalog
from graph_insights import create_insights_router, semantic_relations
from ingest_store import IngestStore
from research_discovery import DiscoveryRequest, discover


A = "We compare our LUNAR model against the ORION baseline under the same protocol."
B = "We propose ORION, a model that estimates the temporal order of events."
EXTRA = " The experimental setting and evaluation protocol are described in the following section."
METHOD = {"kind": "method", "text": "提出 ORION 模型估计事件时序。", "refs": [{"n": 2, "quote": B}]}
PAIR = {"kind": "compares", "text": "LUNAR 与 ORION 在相同协议下对比。",
        "refs": [{"n": 1, "quote": A}, {"n": 2, "quote": B}]}


class GraphInsightsTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.pdf = root / "sample.pdf"
        self.pdf.write_bytes(b"test")
        self.catalog = Catalog(root)
        self.catalog.initialize()
        self.store = IngestStore(self.catalog)
        self.store.initialize()
        self.catalog.save("documents", [
            {"id": k, "metadata": {"filename": name + ".pdf", "title": name + " for temporal estimation"}}
            for k, name in [("a", "LUNAR"), ("b", "ORION")]
        ])
        self.index("a", "v1", A)
        self.index("b", "v1", B)
        app = FastAPI()
        app.include_router(create_insights_router(self.catalog, lambda: nullcontext(object()), lambda: "fake"))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        completion = patch("graph_insights.complete", return_value=json.dumps({"items": [METHOD, PAIR]}))
        self.llm = completion.start()
        self.addCleanup(completion.stop)

    def index(self, key, version, body):
        metadata = {"version_id": version, "page_index": 3, "chunk_index": 0,
                    "rects_json": "[[0.1,0.2,0.8,0.3]]"}
        records = [(key + "-content-" + version, body + EXTRA, metadata),
                   (key + "-refs-" + version, "References\n" + "irrelevant " * 20, metadata)]
        self.store.adopt_legacy(key, version, self.pdf, "gen-" + key + "-" + version, records, False)

    def refine(self, **versions):
        return self.client.post("/api/research/graph/refine", json={
            "document_ids": ["a", "b"], "version_ids": {"a": "v1", "b": "v1", **versions},
        })

    def cache_size(self):
        with self.catalog.connect() as db:
            return db.execute("SELECT COUNT(*) FROM graph_insights").fetchone()[0]

    def graph(self, keys=None, collection=None):
        return discover(self.catalog, DiscoveryRequest(document_ids=keys), collection)

    def test_refine_and_read_proof_in_bound_scope(self):
        response = self.refine()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"notes": 1, "edges": 1})
        self.assertTrue(self.llm.call_args.kwargs["structured"])
        self.assertNotIn("irrelevant", self.llm.call_args.args[2][1]["content"])
        self.assertEqual(self.graph(["a"])["insights"], {})
        self.assertFalse(self.graph(["b"])["edges"])
        data = self.graph()
        source = data["insights"]["b"][0]["proof"]
        self.assertEqual((source["id"], source["version_id"], source["page_index"]), ("b", "v1", 3))
        self.assertEqual(source["excerpt"], B)
        self.assertTrue(source["rects"])
        edge, = [e for e in data["edges"] if e["kind"] == "compares"]
        self.assertEqual((edge["from"], edge["to"]), ("a", "b"))
        self.assertEqual([p["excerpt"] for p in edge["examples"]], [A, B])
        self.llm.assert_called_once()

    def test_invalid_quotes_are_rejected_without_erasing_verified_items(self):
        self.assertEqual(self.refine().status_code, 200)
        self.llm.return_value = json.dumps({"items": [
            dict(METHOD, refs=[dict(n=2, quote="This sentence was never in the evidence.")]),
            dict(METHOD, refs=[dict(n=1, quote=B)]),
            dict(METHOD, refs=[dict(n=53, quote=B)]),
            dict(PAIR, refs=[dict(n=1, quote=A), dict(n=1, quote=A)]),
        ]})
        self.assertEqual(self.refine().status_code, 422)
        self.assertEqual(self.cache_size(), 2)
        self.assertEqual(self.graph()["insights"]["b"][0]["text"], METHOD["text"])

    def test_shared_dataset_alone_cannot_establish_direct_comparison(self):
        first = "We compare baseline results on the MIntRec 2.0 dataset."
        second = "We evaluate our method on the MIntRec 2.0 dataset."
        self.index("a", "v2", first)
        self.index("b", "v2", second)
        self.llm.return_value = json.dumps({"items": [
            dict(PAIR, refs=[dict(n=1, quote=first), dict(n=2, quote=second)]),
        ]})
        self.assertEqual(self.refine(a="v2", b="v2").status_code, 422)
        self.assertEqual(self.cache_size(), 0)

    def test_update_or_deletion_prunes_dependent_insights(self):
        self.assertEqual(self.refine().status_code, 200)
        self.index("a", "v2", A)
        self.assertEqual(self.cache_size(), 1)
        self.assertFalse(any(e["kind"] == "compares" for e in self.graph()["edges"]))
        self.assertEqual(self.refine().status_code, 409)
        self.llm.assert_called_once()
        self.assertEqual(self.refine(a="v2").status_code, 200)
        self.assertEqual(self.cache_size(), 2)
        self.store.remove(["b"])
        self.assertEqual(self.cache_size(), 0)
        self.assertEqual(self.graph()["insights"], {})

    def test_replaced_during_generation_cannot_publish(self):
        def replace(*args, **kwargs):
            self.index("b", "v2", B)
            return json.dumps({"items": [METHOD, PAIR]})

        self.llm.side_effect = replace
        self.assertEqual(self.refine().status_code, 409)
        self.assertEqual(self.cache_size(), 0)

    def test_vectors_fall_back_or_relate_only_similar_documents(self):
        collection = Mock()
        collection.get.side_effect = RuntimeError("index temporarily offline")
        self.assertFalse(any(e["kind"] == "semantic" for e in self.graph(collection=collection)["edges"]))
        self.assertEqual(set(collection.get.call_args.kwargs["ids"]), {"a-content-v1", "b-content-v1"})
        samples = {"a": ["x"], "b": ["y"], "c": ["z"]}
        papers = [{"id": key, "doi": ""} for key in samples]
        self.assertEqual(semantic_relations(None, samples, papers), [])
        collection.get.side_effect = None
        collection.get.return_value = {"ids": ["y", "z", "x"], "embeddings": [[1, 0.1], [0, 1], [1, 0]]}
        edge, = semantic_relations(collection, samples, papers)
        self.assertEqual((edge["from"], edge["to"], edge["kind"]), ("a", "b", "semantic"))
        self.assertAlmostEqual(edge["weight"], 0.995)
        papers[0]["doi"] = papers[1]["doi"] = "10.1000/example"
        self.assertEqual(semantic_relations(collection, samples, papers), [])
        self.llm.assert_not_called()
