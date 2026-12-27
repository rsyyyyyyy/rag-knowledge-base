from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from child_search import shortlist
from knowledge_search import KnowledgeScope
from task_entry import Classification
from t3_retrieval import (ReadingUnavailable, execute_t3, lexical_terms, merged_intervals,
                          rank_mmr, _cosines)
import test_child_search as fixtures


def ready(ids=(), folders=(), *, separate=False, section=None):
    targets = ids if ids and (separate or len(ids) == 1) else [None]
    return Classification(type="T3", question="标注一致率是多少？", status="ready",
                          target=dict(document_ids=list(ids), folder_ids=list(folders)),
                          coverage="per_document" if separate else "global",
                          queries=[dict(document_id=k, query="What was the agreement?",
                                        keywords=["agreement"], section=section) for k in targets])


class RankingTest(TestCase):
    def test_validate_per_paper_template_and_bindings(self):
        for task in [ready(["one", "two"], separate=True), ready(["one"]),
                     ready(["one", "two"]), ready(folders=["one"], separate=True)]:
            obj = task.model_dump(exclude_unset=True)
            obj["queries"][0]["document_id"] = "wrong"
            with self.assertRaises(ValueError):
                Classification.model_validate(obj)
        with self.assertRaises(ValueError):
            ready(["one"], ["two"])

    def test_preserve_names_and_numbers_not_section_and_extension(self):
        terms = lexical_terms(ready().queries[0], "AgentAuditor.pdf 第 3.2 节对 FINCH 和 GPT-4 做了什么？")
        self.assertIn("FINCH", terms)
        self.assertIn("GPT-4", terms)
        self.assertNotIn("AgentAuditor.pdf", terms)
        self.assertNotIn("3.2", terms)

    def test_protect_single_lane_head(self):
        hits = [dict(child_id=str(i), rank_signals={"vector": i+3}, rrf_rank=i) for i in range(1, 21)]
        hits[-1]["rank_signals"] = {"lexical": 3}
        self.assertEqual([h["rrf_rank"] for h in shortlist(hits)], [*range(1,16),20])

    def test_mmr_restores_chroma_order_and_spreads_duplicates(self):
        hits = [dict(child_id=str(i), document_id=d, rerank_score=score)
                for i, (score,d) in enumerate([(10,"a"), (9,"b"), (8,"a"), (0,"b")])]
        store = Mock()
        store.get.return_value = dict(ids=["3","1","2","0"], embeddings=[[1,1],[3,0],[0,1],[1,0]])
        sim = _cosines(store, hits)
        self.assertEqual(sim[0,1], 1.)
        self.assertEqual(sim[0,2], 0.)
        result = rank_mmr(hits, sim)
        self.assertEqual([x["child_id"] for x in result[:2]], ["0","2"])
        self.assertEqual(len(result), 4)
        self.assertEqual(rank_mmr(hits, sim, diversify=True)[1]["child_id"], "1")
        for hit in hits:
            hit["rerank_score"] = 0
        self.assertEqual(rank_mmr(hits, np.zeros((4,4))), hits)

    def test_merge_only_overlapping_originals(self):
        def child(doc, start, end):
            return dict(document_id=doc, generation="g", section_id="s",
                        spans=[dict(chunk_id="c", source_start=start, source_end=end)])
        parts = merged_intervals([child("one", 10, 21), child("two", 11, 23),
                                  child("one", 4, 15), child("one", 30, 32)])
        self.assertEqual([(k[0],lo,hi) for _,k,lo,hi in parts],
                         [("one",4,21), ("two",11,23), ("one",30,32)])


class RetrievalTest(TestCase):
    def setUp(self):
        self.fx = fixtures.ChildSearchTest()
        self.addCleanup(self.fx.doCleanups)
        self.fx.setUp()
        self.fx.catalog.save("folders", [dict(id=x,name=x) for x in ["one","two"]])
        self.service = self.fx.service
        self.scope = KnowledgeScope()
        self.fx.index.translate = Mock(side_effect=AssertionError("Do not translate a planned query"))

    def test_section_is_applied_before_retrieval_and_maps_back_to_evidence(self):
        with patch.object(self.fx.index, "_vector", return_value={}) as vector:
            ret = execute_t3(ready(["one"],section="1"), self.service, self.scope)
        query, gens, depth, sections = vector.call_args.args
        self.assertEqual((query, gens, depth), ("What was the agreement?", ["g1"], 30))
        self.assertEqual({h["section_id"] for h in ret.batches[0].first}, sections)
        self.assertEqual({s["id"] for s in ret.sources}, {"one"})
        self.assertTrue(any("Alpha" in s["excerpt"] for s in ret.sources))
        self.fx.index.translate.assert_not_called()

    def test_out_of_scope_and_absent_section_do_not_broaden(self):
        for task in [ready(["two"]), ready(folders=["two"]), ready(["one"], section="8.3")]:
            with self.assertRaises(ReadingUnavailable):
                execute_t3(task, self.service, self.fx.scope)

    def test_per_document_template_and_order(self):
        for task, expected in [(ready(separate=True), ["one","two"]),
                               (ready(["two","one"],separate=True), ["two","one"]),
                               (ready(folders=["two"]), ["two"])]:
            result = execute_t3(task, self.service, self.scope)
            self.assertEqual([b.document_ids for b in result.batches], [[d] for d in expected])
            for batch in result.batches:
                self.assertEqual({h["document_id"] for h in batch.first}, set(batch.document_ids))

    def test_changed_version_disallows_stale_sources(self):
        with patch.object(self.service, "_active", side_effect=[{"one": ("g1","g1")}, {"one": ("new","new")}]):
            with self.assertRaisesRegex(ReadingUnavailable, "版本"):
                execute_t3(ready(["one"]), self.service, self.scope)

    def test_failed_models_keep_ranked_pool(self):
        self.fx.index.rerank = Mock(side_effect=RuntimeError("offline"))
        with self.assertLogs(level="WARNING"):
            result = execute_t3(ready(), self.service, self.scope)
        batch, = result.batches
        self.assertFalse(batch.stats["reranked"])
        self.assertFalse(batch.stats["mmr"])
        self.assertEqual(batch.first, batch.candidates)
        self.assertEqual({s["id"] for s in result.sources}, {"one","two"})
