import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from test_t3_assessment import child
from t3_assessment import prepare
import t3_assessment_v2 as v2
import t3_assessment_v3 as v3
import t3_assessment_v4 as v4


class SearchProposalTest(TestCase):
    def setUp(self):
        first = child("first", "Only the mean measurement was reported.")
        reserve = child("second", "This hidden phrase contains 83%.")
        self.question = "测试条件下的时延中位数是多少？"
        self.batch = SimpleNamespace(candidates=[first, reserve], first=[first], reserve=[reserve],
                                     query="What is the median latency in the test setting?",
                                     keywords=["latency"])
        self.headings = {"a":[("timing", "3.1 Latency"), ("cost", "3.2 Cost")]}
        data, handles = prepare(self.question, self.batch, self.headings)
        self.base = v3.upgrade(v2.upgrade(dict(payload=data, handles=handles), {}))
        self.record = v4.upgrade(self.base)
        self.pred = dict(points=[dict(need="条件下的中位数", scope="na", state="missing",
                                     refs=[], finding="缺少中位数")],
                         sufficient=False, action="search_evidence", targets=["S1"],
                         query="Median inference latency under the test configuration",
                         keywords=["median inference latency","test setting"], why="需查时延专节")

    def resolve(self, **changes):
        return v4.resolve(json.dumps(dict(self.pred, **changes)), self.record)

    def test_same_wire_evidence_as_previous(self):
        self.assertEqual(self.record, self.base)
        payload = json.dumps(self.record["payload"])
        self.assertNotIn("hidden phrase", payload)
        self.assertNotIn("83%", payload)

    def test_scoped_and_open_search(self):
        hard = self.resolve()
        self.assertFalse(hard["errors"])
        self.assertEqual(hard["decision"]["targets"], ["S1"])
        self.assertIsNone(hard["section_hint"])
        soft = self.resolve(targets=[], prefer_section="S1")
        self.assertFalse(soft["errors"])
        self.assertEqual(soft["decision"]["targets"], [])
        self.assertEqual(soft["section_hint"]["id"], "S1")
        self.assertEqual(soft["changes"], [])

    def test_disallow_unseen_or_conflicting_destinations(self):
        self.assertIn("invalid_target", self.resolve(targets=["S9"])["errors"])
        self.assertIn("unknown_section_preference", self.resolve(targets=[],prefer_section="S9")["errors"])
        self.assertIn("invalid_section_preference", self.resolve(prefer_section="S2")["errors"])
        self.assertIn("invalid_section_preference", self.resolve(
            action="read_candidates", targets=["C2"], query="", keywords=[],
            prefer_section="S1")["errors"])

    def test_rewrites_do_not_guess_values(self):
        self.assertIn("unverified_numeric_constraint",
                      self.resolve(query="Median inference latency below 45 ms")["errors"])
        self.assertIn("unverified_numeric_constraint",
                      self.resolve(keywords=["latency", "45 ms"])["errors"])
        self.assertIn("underspecified_query", self.resolve(query="find latency")["errors"])
        self.assertIn("repeated_search", self.resolve(query=self.batch.query.upper())["errors"])
        self.assertIn("repeated_search",
                      self.resolve(query=self.batch.query+" latency analysis")["errors"])
        self.assertIn("duplicate_keyword",
                      self.resolve(keywords=["median latency", "Median Latency."])["errors"])
        self.assertIn("invalid_rewrite", self.resolve(query="查找 median inference latency results")["errors"])

    def test_fallback_is_explicit_and_preserves_state(self):
        raw = json.dumps(dict(self.pred, query=""))
        self.assertTrue(v4.validate_text(raw,self.record)[1])
        final = self.resolve(query="")
        self.assertFalse(final["errors"])
        self.assertEqual(final["changes"], ["query"])
        for k in ("points","action","sufficient","targets"):
            self.assertEqual(final["decision"][k], self.pred[k])
        self.assertTrue(self.resolve(query="",keywords=[])["errors"])
        self.assertTrue(self.resolve(query="",keywords=["latency"])["errors"])

    def test_missing_cannot_cite_a_preview(self):
        self.pred["points"][0]["refs"] = ["C2"]
        self.assertIn("unknown_or_duplicate_ref", self.resolve()["errors"])

    def test_only_complete_single_candidate_can_preempt_a_count_search(self):
        data = self.record["payload"]
        data["query"] = "How many articles were included in the pilot dataset?"
        proposal = dict(query="Number of articles in the pilot dataset", keywords=["pilot dataset", "article count"])
        c = data["candidates"][0]
        c.update(hits=["pilot","dataset"], tags=["数量","规模与覆盖"])
        self.assertEqual(self.resolve(**proposal)["decision"]["action"], "search_evidence")
        c["hits"].append("articles")
        result = self.resolve(**proposal)
        self.assertEqual(result["changes"], ["nearby_before_search"])
        self.assertEqual(result["decision"]["targets"], ["C2"])
        self.assertFalse(result["decision"]["sufficient"])
        self.assertEqual(result["decision"]["query"], "")
        self.assertIsNone(v4.section_plan(data,result))
        data["candidates"].append(dict(c,id="C3"))
        self.assertEqual(self.resolve(**proposal)["decision"]["action"], "search_evidence")

    def test_named_section_with_one_related_expandable_block(self):
        data = self.record["payload"]
        data["query"] = "What was reported in the discussion?"
        data["outline"][0]["title"] = "3 Discussion"
        data["evidence"][0].update(section="3 Discussion", expandable=True)
        self.record["original"]["payload"]["evidence"][0]["section"] = "3 Discussion"
        data["parent_hints"]["E1"] = {"after":[dict(hits=[], tags=["比较结果"])]}
        opts = dict(query="The reported mean measurement in the discussion")
        x = self.resolve(**opts)
        self.assertEqual(x["decision"]["action"], "read_parent")
        self.assertEqual(x["decision"]["targets"], ["E1"])
        data["evidence"][0]["expandable"] = False
        self.assertEqual(self.resolve(**opts)["decision"]["action"], "search_evidence")

    def test_ambiguous_valid_sections_can_only_become_priority_in_original_scope(self):
        data = self.record["payload"]
        data["section_limit"] = "3"
        data["query"] = "How many hours did training require?"
        opts = dict(query="Total hours spent on training", keywords=["hours", "training time"])
        # The original Chinese question is about latency. Do not resolve conflicting units.
        self.assertTrue(self.resolve(**opts,targets=["S1","S2"])["errors"])
        data["question"] = "训练总计耗费多少小时？"
        x = self.resolve(**opts,targets=["S1","S2"])
        self.assertFalse(x["errors"])
        self.assertEqual(x["decision"]["targets"], [])
        plan = v4.section_plan(data, x)
        self.assertEqual(plan["section_limit"], "3")
        self.assertEqual(plan["priority"]["id"], "S2")
        self.assertTrue(self.resolve(**opts,targets=["S1","S1"])["errors"])
        self.assertTrue(self.resolve(**opts,targets=["S1","S99"])["errors"])
        data["outline"].append(dict(id="S3",doc="D1",title="3.3 Cost of evaluation"))
        self.assertTrue(self.resolve(**opts,targets=["S1","S2"])["errors"])

    def test_finished_explanations_can_only_reuse_supported_findings(self):
        point = dict(need="统计量",state="supported",scope="matched",refs=["E1.1"],finding="仅报告均值。")
        text = dict(action="finish",sufficient=True,targets=[],points=[point])
        self.assertTrue(v4.validate_text(json.dumps(text),self.record)[1])
        x = v4.resolve(json.dumps(text), self.record)
        self.assertFalse(x["errors"])
        self.assertEqual(x["decision"]["why"], point["finding"])
        self.assertEqual(x["changes"], ["why_from_findings"])
        point["state"] = "partial"
        self.assertTrue(v4.resolve(json.dumps(text), self.record)["errors"])

    def test_unused_options_are_never_forwarded_to_local_reads(self):
        x = self.resolve(action="read_candidates",targets=["C2"])
        self.assertFalse(x["errors"])
        self.assertEqual(x["decision"]["query"], "")
        self.assertEqual(x["decision"]["keywords"], [])
        self.assertEqual(x["changes"], ["discard_unused_search_options"])
        self.assertTrue(self.resolve(action="read_candidates",targets=["C9"])["errors"])

    def test_one_request_no_tools_even_for_a_rejected_suggestion(self):
        client = Mock()
        request = client.chat.completions.create
        response = json.dumps(dict(self.pred,targets=["S9"]))
        request.return_value = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=response), finish_reason="stop")], model="test",usage=None)
        result = v4.evaluate_batch(client,"test",self.question,self.batch,self.headings,{})
        request.assert_called_once()
        kwargs = request.call_args.kwargs
        self.assertFalse({"tools","functions","tool_choice"}.intersection(kwargs))
        self.assertEqual(json.loads(kwargs["messages"][1]["content"]), self.base["payload"])
        self.assertIsNone(result["suggestion"])
        self.assertIsNone(result["section_hint"])
        self.assertIn("invalid_target",result["errors"])
