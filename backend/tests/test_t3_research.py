"""Synthetic candidates only. No database, model or embedding provider."""
from unittest import TestCase
from unittest.mock import Mock

from t3_research import search_variants


def hit(key, section="whole", score=0.01):
    return dict(child_id=key, document_id="doc", generation="gen", version_id="v",
                section_id=section, content=f"passage {key}", fusion_score=score,
                spans=[dict(chunk_id="chunk-"+key)])


class SearchVariantsTest(TestCase):
    def setUp(self):
        self.active = {"doc":("gen","v")}
        self.index = Mock()
        self.full = [hit("old"), hit("f1"), hit("f2"), hit("f3"), hit("p1","part")]
        self.focused = [hit("p1","part",0.04), hit("p2","part",0.03)]
        self.scores = {"f1":9, "f2":8, "f3":7, "p1":2, "p2":1}
        self.index.search.side_effect = lambda *a,sections,**kw: (
            self.focused if sections == {"part"} else self.full)
        self.index.rerank.side_effect = lambda q,hits: [
            self.scores[h["child_id"]] for h in hits]
        self.index.collection.get.side_effect = lambda ids,include: {
            "ids":list(reversed(ids)),
            "embeddings":[[int(i==j) for i in range(len(ids))] for j in reversed(range(len(ids)))]}

    def search(self, **overrides):
        options = dict(index=self.index, active=self.active, sections={"whole","part"},
                       priority="part", query="Compute resources consumed", keywords=["compute cost"],
                       original="How much GPU compute?",seen={"old"})
        return search_variants(**dict(options,**overrides))

    def test_three_distinct_lists_and_shared_computation(self):
        variants, stats = self.search()
        self.assertEqual(self.index.search.call_count,2)
        calls = self.index.search.call_args_list
        self.assertEqual([c.kwargs["sections"] for c in calls], [{"whole","part"},{"part"}])
        self.assertEqual(calls[0].args[0],calls[1].args[0])
        for call in calls:
            self.assertIn("GPU",call.kwargs["keywords"])
            self.assertNotIn("old",call.kwargs["keywords"])
            self.assertFalse(call.kwargs["use_rerank"])
        self.index.rerank.assert_called_once()
        self.index.collection.get.assert_called_once()
        self.assertEqual((stats["unique"],stats["shared"],stats["scored"]), (5,1,5))
        self.assertEqual([h["child_id"] for h in variants["full"]],["f1","f2","f3","p1"])
        self.assertEqual([h["child_id"] for h in variants["priority"]],["p1","p2"])
        merged = variants["combined"]
        self.assertEqual([h["child_id"] for h in merged[:3]],["f1","f2","p1"])
        self.assertEqual([h["mmr_rank"] for h in merged],[1,2,3,4,5])
        self.assertEqual(merged[2]["scope_ranks"],{"full":4,"priority":1})
        self.assertEqual(merged[2]["spans"],[{"chunk_id":"chunk-p1"}])
        self.assertNotIn("mmr_rank",self.full[1])
        self.assertEqual(variants["full"][-1]["mmr_rank"],4)

    def test_protects_full_head_when_priority_scores_dominate(self):
        self.focused.append(hit("p3","part"))
        self.scores.update(p2=12,p3=11)
        variants, _ = self.search(limit=2)
        self.assertEqual({h["child_id"] for h in variants["combined"][:2]}, {"p2","f1"})

    def test_scope_violation_fails_closed(self):
        with self.assertRaises(ValueError):
            self.search(sections={"whole"})
        self.index.search.assert_not_called()
        self.full.append(hit("leak","unrelated"))
        with self.assertRaises(ValueError):
            self.search()
        self.index.rerank.assert_not_called()
        self.full[-1].update(section_id="whole",version_id="obsolete")
        with self.assertRaises(ValueError):
            self.search()

    def test_missed_or_absent_priority_does_not_simulate_a_focused_result(self):
        variants, _ = self.search(priority=None)
        self.index.search.assert_called_once()
        self.assertFalse(variants["priority"])
        self.assertEqual([h["child_id"] for h in variants["full"]],
                         [h["child_id"] for h in variants["combined"]])
        self.focused.clear()
        variants, _ = self.search()
        self.assertFalse(variants["priority"])
        self.assertTrue(variants["full"])

    def test_empty_filters_and_no_results(self):
        for overrides in [dict(sections=set(), priority=None),dict(active={})]:
            variants, _ = self.search(**overrides)
            self.assertFalse(any(variants.values()))
        self.index.search.assert_not_called()
        variants, _ = self.search(seen={"old",*self.scores})
        self.assertFalse(any(variants.values()))
        self.index.collection.get.assert_not_called()
        self.index.rerank.assert_not_called()

    def test_fallback_rank_fusion_when_models_are_missing(self):
        self.index.rerank.side_effect = lambda q,hits: [float("nan")]*len(hits)
        self.index.collection.get.side_effect = RuntimeError("synthetic missing vector")
        with self.assertLogs("t3_research",level="WARNING"):
            variants, stats = self.search()
        self.assertFalse(stats["mmr"])
        self.assertFalse(stats["reranked"])
        self.assertEqual(variants["combined"][0]["child_id"],"p1")
        self.assertEqual(variants["full"][0]["child_id"],"f1")
