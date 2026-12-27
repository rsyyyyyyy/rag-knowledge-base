"""Exercise the actual state machine in memory with scripted model responses."""
import json
from unittest import TestCase
from unittest.mock import Mock, patch

import test_t3_supplement as fixtures
from test_t3_expansion import hit
import t3_loop as loop
from t3_planner import Decision, verify


def decision(action, targets=(), refs=(), state=None, **kwargs):
    data = dict(action=action,targets=list(targets),reference=dict(status="not_needed"),
                points=[dict(id="P1",need="数据",state=state or ("supported" if refs else "missing"),
                             finding="data",refs=list(refs))],
                why="核对数据",sufficient=action=="finish",answer="data" if action=="finish" else "")
    return Decision.model_validate({**data,**kwargs})


class LoopTest(TestCase):
    def setUp(self):
        self.fx = fixtures.PoolTest()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.db = self.fx.db
        self.seed = self.fx.pool.seed

    def run_case(self, *steps, **opts):
        turns = [ (step,[],dict(prompt_tokens=12,completion_tokens=3,total_tokens=15),step.model_dump_json())
                  for step in steps]
        log = []
        with patch("t3_loop.ask",side_effect=turns) as api:
            result = loop.run_loop(self.db,self.seed,Mock(),None,Mock(),"test",on_step=log.append,**opts)
        self.assertEqual(len(log),api.call_count)
        self.assertEqual(result["usage"]["total_tokens"],len(log)*15)
        json.dumps(result)
        return result

    def test_citation_after_multiple_reads_and_final_turn_at_budget(self):
        r = self.run_case(decision("read_candidates",["C2"]),
                          decision("read_parent",["E2"],["E2.2"],"partial"),
                          decision("finish",refs=["E2.2","E3.1"]),
                          limits=loop.Limits(max_steps=2))
        self.assertEqual(r["status"],"sufficient")
        self.assertEqual(r["tool_count"],2)
        self.assertEqual(r["citations"]["E2.2"][0]["excerpt"],"example")
        self.assertEqual(r["citations"]["E3.1"][0]["excerpt"],"omega")
        self.assertEqual(len(r["steps"][-1]["request"]["history"]),2)
        self.assertEqual(len(r["steps"][0]["request"]["history"]),0)

    def test_two_no_gain_reads_exhaust(self):
        r = self.run_case(decision("read_candidates",["C2"]),
                          decision("read_parent",["E1"]),
                          decision("search_evidence",query="further details for the example",keywords=["example"]))
        self.assertEqual(r["status"],"exhausted")
        self.assertEqual(r["steps"][-1]["stalls"],2)

    def test_invalid_references_do_not_replace_memory(self):
        r = self.run_case(decision("read_candidates",["C2"]),
                          decision("finish",refs=["V1"]),decision("finish",refs=["E9.1"]))
        self.assertEqual(r["tool_count"],1)
        self.assertEqual(r["status"],"exhausted")
        self.assertEqual(r["answer"],"")
        self.assertIn("check_refs_P1",r["steps"][-1]["request"]["previous_error"]["errors"])

    def test_budget_refuses_next_operation(self):
        r = self.run_case(decision("read_candidates",["C2"]),decision("read_parent",["E2"]),
                          limits=loop.Limits(max_steps=1))
        self.assertEqual(r["status"],"budget_exceeded")
        self.assertEqual(r["tool_count"],1)
        self.assertFalse(r["steps"][-1]["obtained"])

    def test_conflict_cannot_finish(self):
        r = self.run_case(decision("read_candidates",["C2"]),
                          decision("stop",refs=["E1.1","E2.2"],state="conflict"))
        self.assertEqual(r["status"],"conflict")
        self.assertFalse(r["answer"])

    def test_discovered_visual_has_no_text_or_implicit_read(self):
        pool = self.fx.pool
        new = loop._discover(self.db,pool,[hit()])
        self.assertEqual(len(new),1)
        self.assertFalse(pool.opened)
        self.assertNotIn("content",new[0])
        self.assertEqual(pool.visual_anchors["V1"],("a","b2","p"))
        self.assertEqual(loop._discover(self.db,pool,[hit()]),[])
        with self.assertRaises(ValueError):
            loop._discover(self.db,pool,[dict(hit(),section_id="outside")])

    def test_comparison_requires_real_operands_and_verified_difference(self):
        src = {"V1":"control 60.11%","V2":"test 65.99%"}
        d = decision("finish",refs=list(src),reference=dict(status="identified",label="control",ref="V1"),
                     answer="5.88 个百分点",
                     difference=dict(left="65.99",right="60.11",result="5.88",unit="pp",
                                     left_ref="V2",right_ref="V1"))
        self.assertFalse(verify(d,None,src))
        d.difference.right_ref="V2"
        self.assertIn("operand_missing_from_source",verify(d,None,src))
        d.difference.result="5.87"
        self.assertIn("difference_mismatch",verify(d,None,src))
        d.reference.status="unresolved"
        self.assertIn("unresolved_reference",verify(d,None,src))

    def test_local_optimum_requires_cross_setting_check(self):
        view = dict(question="最优方案",query="compare best performance",
                    read_objects=[dict(id="V2",kind="figure")],
                    visuals=[dict(id="V9",kind="table",title="Impact of sample selection rules",
                                  hits=["model","data"],measurements=True)])
        sources = {"E6.1":"Best across learning rates and sample-\nselection rules."}
        factors = loop._unverified_factors(view,sources)
        self.assertEqual(factors[0]["unread"],"V9")
        self.assertEqual(factors[0]["source"],"E6.1")
        view["visuals"][0]["title"]="Computation costs"
        self.assertEqual(loop._unverified_factors(view,sources),[])

    def test_unseen_objects_cannot_be_selected_or_cited(self):
        view = dict(visuals=[],candidates=[],question="相差多少")
        d = decision("read_visual",["V1"])
        self.assertIn("choose_a_visible_visual",loop._check_turn(d,None,{},view))
        d = decision("finish",refs=["E1.1"],
                     reference=dict(status="identified",label="control",ref="E1.1"))
        self.assertIn("supply_verified_numeric_difference",
                      loop._check_turn(d,None,{"E1.1":"control 14"},view))

    def test_visual_anchor_survives_a_second_merge_without_duplicate_ids(self):
        pool = self.fx.pool
        obj = loop._discover(self.db,pool,[hit()])[0]
        pool.execute(self.db,fixtures.proposal())
        self.assertEqual(len(pool.current["payload"]["visuals"]),1)
        self.assertEqual(pool.current["payload"]["visuals"][0]["id"],obj["id"])
        self.assertEqual(pool.current["payload"]["visuals"][0]["linked"],["E2"])

    def test_derived_answer_needs_evidence_and_keeps_citations(self):
        r = self.run_case(decision("read_candidates",["C2"]),
                          decision("finish",refs=["E1.1","E2.2"],state="derived"))
        self.assertEqual(r["status"],"sufficient")
        self.assertEqual(set(r["citations"]),{"E1.1","E2.2"})
        self.assertIn("check_refs_P1",verify(decision("finish",state="derived"),None,{}))

    def test_partial_answer_requires_reassessment(self):
        r = self.run_case(decision("finish",refs=["E1.1"],state="partial"),
                          decision("finish",refs=["E1.1"],state="derived"))
        self.assertEqual(r["status"],"sufficient")
        feedback = r["steps"][-1]["request"]["previous_error"]
        self.assertEqual(feedback["unresolved"],["P1"])
        self.assertIn("inconsistent_stop",feedback["errors"])

    def test_stop_must_search_first_explicit_stop_has_separate_notice(self):
        early = decision("stop",answer="无依据")
        self.assertIn("search_for_missing_fact_before_stopping",
                      loop._check_turn(early,None,{},dict(remaining=dict(steps=6,searches=3))))
        self.assertFalse(loop._check_turn(early,None,{},dict(
            remaining=dict(steps=4,searches=2),coverage=dict(searches=1))))
        conflict = decision("stop",state="conflict",refs=["E1.1","E2.2"],answer="来源不一致")
        r = self.run_case(decision("read_candidates",["C2"]),conflict)
        self.assertEqual(r["status"],"conflict")
        self.assertEqual(r["steps"][-1]["termination"],"stop")
        self.assertEqual(r["notice"],"来源不一致")
        self.assertFalse(r["answer"])
        self.assertEqual(len(r["citations"]),2)

    def test_visual_dispatch_independent_budget_and_preflight(self):
        d = decision("read_visual",["V1","V2"])
        pool = self.fx.pool
        pool.handles.update(V1=["a","obj1"],V2=["a","obj2"])
        def dispatch(guard):
            return loop._dispatch(self.db,pool,d,None,None,guard,{})
        with patch("t3_loop.tools._proposal"), patch("t3_loop._execute") as execute:
            execute.side_effect = [(dict(event={"added":[vid]}),{}) for vid in d.targets]
            with self.assertRaises(ValueError):
                dispatch(loop.Guard(loop.Limits(max_visuals=1)))
            with self.assertRaises(ValueError):
                dispatch(loop.Guard(loop.Limits(max_steps=1)))
            pool.handles["V2"] = ["a","obj1"]
            with self.assertRaisesRegex(ValueError,"duplicate_target"):
                dispatch(loop.Guard())
            execute.assert_not_called()
            pool.handles["V2"] = ["a","obj2"]
            guard = loop.Guard()
            trace = dispatch(guard)
            self.assertEqual(guard.steps,2)
            self.assertEqual(guard.visuals,2)
            self.assertEqual(trace["event"]["added"],d.targets)
            self.assertEqual([x["targets"] for x in trace["operations"]],[["V1"],["V2"]])
            with self.assertRaisesRegex(ValueError,"duplicate_target"):
                dispatch(guard)
            self.assertEqual(execute.call_count,2)

    def test_pinned_version_change_between_model_and_action(self):
        def changed(*args):
            self.db.execute("UPDATE active_indexes SET version_id='changed'")
            return decision("read_candidates",["C2"]),[],{},""
        with patch("t3_loop.ask",side_effect=changed),self.assertRaises(LookupError):
            loop.run_loop(self.db,self.seed,Mock(),None,Mock(),"test")
