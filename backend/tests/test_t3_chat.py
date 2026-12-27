"""Connect the real child index, evidence pool, controller and source projection."""
import json
from unittest import TestCase
from unittest.mock import patch

import test_t3_retrieval as fixture
from test_t3_loop import decision
from t3_chat import assess_retrieval, bind_review, _clean
from t3_retrieval import ReadingUnavailable, execute_t3


def reply(d):
    return d, [], dict(total_tokens=27), d.model_dump_json()


class AgentChatTest(TestCase):
    def setUp(self):
        fx = fixture.RetrievalTest()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        self.service = fx.service
        self.scope = fx.scope
        self.steps = []

    def run_chat(self, task, responder):
        retrieval = execute_t3(task, self.service, self.scope)
        with patch("t3_loop.ask", side_effect=responder):
            return assess_retrieval(task, retrieval, self.service, self.scope, None, "test", None,
                                    progress=lambda *args:self.steps.append(args))

    def test_per_paper_citations_have_distinct_numbers_and_reject_unseen_ids(self):
        def respond(client, model, view, images):
            self.assertEqual(len(view["documents"]), 1)
            self.assertEqual(view["section_limit"], "1")
            return reply(decision("finish", refs=["E1.1"]))
        # The in-memory vector fixture only implements document filters.
        with patch.object(self.service.ingestion.child_index, "_vector", return_value={}):
            rev = self.run_chat(fixture.ready(["one","two"], separate=True, section="1"), respond)
        self.assertEqual(rev.tokens, 54)
        self.assertEqual(rev.report["model_calls"], 2)
        self.assertFalse(rev.terminal_text)
        a, b = json.loads(rev.notes)
        self.assertEqual([a["paper"],b["paper"]],["one.pdf","two.pdf"])
        first = a["facts"][0]["sources"]
        second = b["facts"][0]["sources"]
        self.assertTrue(first and second and set(first).isdisjoint(second))
        bound, sources, _, audit = bind_review("错引 [ID:999]", rev.sources, rev)
        self.assertNotIn("999",bound)
        self.assertTrue(audit["used_checked_facts"])
        self.assertEqual({s["id"] for s in sources},{"one","two"})
        self.assertEqual([s[0] for s in self.steps],["assessment","assessment"])

    def test_invalid_replies_never_promote_unvalidated_material(self):
        r = self.run_chat(fixture.ready(["one"]), lambda *a: reply(
            decision("finish",refs=["V999"],answer="unverified")))
        self.assertFalse(r.sources)
        self.assertNotIn("unverified",r.terminal_text)
        self.assertEqual(r.report["groups"][0]["termination"],"invalid")
        self.assertEqual(r.tokens,54)

    def test_no_hits_never_asks_an_unscoped_model(self):
        with patch.object(self.service.ingestion.child_index,"search",return_value=[]):
            rev = self.run_chat(fixture.ready(["one"]),lambda *args:self.fail("empty evidence"))
        self.assertEqual(rev.tokens,0)
        self.assertFalse(rev.sources)
        self.assertIn("没有检索到",rev.terminal_text)

    def test_child_id_repair_gives_valid_options_without_fabricating_a_citation(self):
        def respond(client, model, view, images):
            repair = view["previous_error"]
            if not repair:
                return reply(decision("finish",refs=["E1"]))
            self.assertEqual(repair["rejected_refs"],{"P1":["E1"]})
            self.assertNotIn("E1",repair["citable_ids"])
            self.assertIn("E1.1",repair["citable_ids"])
            return reply(decision("finish",refs=["E1.1"]))
        rev = self.run_chat(fixture.ready(["one"]),respond)
        self.assertEqual(rev.report["model_calls"],2)
        self.assertFalse(rev.terminal_text)
        self.assertEqual({s["id"] for s in rev.sources},{"one"})

    def test_unavailable_version_during_call(self):
        def change(*args):
            with self.service.catalog.connect() as db, db:
                db.execute("UPDATE active_indexes SET version_id='replaced' WHERE doc_id='one'")
            return reply(decision("finish",refs=["E1.1"]))
        with self.assertRaisesRegex(ReadingUnavailable,"版本"):
            self.run_chat(fixture.ready(["one"]),change)

    def test_cleanup_preserves_product_version(self):
        self.assertEqual(_clean("DeepSeek V3（E1.2）"),"DeepSeek V3")
        self.assertEqual(_clean("表明 E4 段落和片段 E12 均有提及（E6）").split(),
                         ["表明", "段落和片段", "均有提及"])
        self.assertEqual(_clean("实验组 E4 和 E5"), "实验组 E4 和 E5")
