import unittest

from score_t3_suite import count_tools, evaluate, summarize, validate


def tool(name, target, *, query="", executed=True):
    step = dict(action=name, targets=[target], errors=[], decision=dict(query=query))
    if executed:
        step.update(event={"added":[target]}, operation_keys=[target])
    return step


def visual_calls(*keys):
    aliases = [f"V{i+1}" for i in range(len(keys))]
    operations = [dict(targets=[alias], operation_keys=[key]) for alias, key in zip(aliases, keys)]
    return dict(action="read_visual", targets=aliases, errors=[], operations=operations,
                event={"added": aliases}, operation_keys=list(keys))


class ScoringTests(unittest.TestCase):
    def test_one_proposal_can_read_two_visuals(self):
        counts = count_tools([visual_calls("k1", "k2")])
        self.assertEqual(counts["proposals"], 1)
        self.assertEqual(counts["tools"], 2)
        self.assertEqual(counts["read_visual"], 2)
        self.assertEqual(counts["repeated_tools"], 0)

    def test_candidate_batch_is_one_execution(self):
        step = tool("read_candidates", "C3")
        step.update(targets=["C3", "C4"], operation_keys=["k1", "k2"])
        counts = count_tools([step])
        self.assertEqual(counts["tools"], 1)
        self.assertEqual(counts["read_candidates"], 1)

    def test_split_duplicate_counts_each_repeated_source(self):
        counts = count_tools([visual_calls("k1", "k2"), visual_calls("k2", "k1")])
        self.assertEqual(counts["tools"], 4)
        self.assertEqual(counts["repeated_tools"], 2)
        self.assertEqual(counts["repeated_proposals"], 1)
        self.assertEqual(count_tools([visual_calls("k1", "k1")])["repeated_tools"], 1)

    def test_inconsistent_split_logs_are_rejected(self):
        step = visual_calls("k1", "k2")
        for ops in ([], step["operations"][:1], step["operations"][::-1],
                    [step["operations"][0], dict(targets=["V9"], operation_keys=["k2"])]):
            with self.subTest(ops=ops), self.assertRaisesRegex(ValueError, "visual dispatch"):
                count_tools([dict(step, operations=ops)])
        del step["operations"]
        with self.assertRaisesRegex(ValueError, "Missing visual dispatch log"):
            count_tools([step])

    def test_proposal_retry_is_not_a_second_execution(self):
        bad = tool("read_visual", "V2", executed=False)
        bad["errors"] = ["choose_a_visible_visual"]
        counts = count_tools([bad, tool("read_visual", "V2")])
        self.assertEqual(counts["repeated_proposals"], 1)
        self.assertEqual(counts["rejected_tools"], 1)
        self.assertEqual(counts["tools"], 1)
        self.assertEqual(counts["repeated_tools"], 0)

    def test_duplicate_uses_source_object_not_ephemeral_alias(self):
        first, second = tool("read_parent", "E1"), tool("read_parent", "E2")
        first["operation_keys"] = second["operation_keys"] = ["parent-1"]
        self.assertEqual(count_tools([first, second])["repeated_tools"], 1)
        self.assertEqual(count_tools([first])["repeated_tools"], 0)

    def test_search_scope_and_query_both_matter(self):
        def search(scope, query):
            return tool("search_evidence", scope, query=query)
        steps = [search("S1", "P95 cost"), search("S2", "P95 cost"),
                 search("S2", "P90 cost"), search("S1", "p95 COST?")]
        self.assertEqual(count_tools(steps)["repeated_tools"], 1)

    def setUp(self):
        self.case = dict(id=31, question="q", group="absent", expect="absent")
        usage = dict(total_tokens=5, prompt_tokens=3, completion_tokens=2)
        self.record = dict(id=31, question="q", usage=dict(usage), answer="", citations={},
                           status="exhausted", tool_count=0, start=1, end=2, seconds=1,
                           tool_seconds=0, model_seconds=1,
                           steps=[dict(action="stop", termination="stop", round=0,
                                       status="exhausted", usage=dict(usage))])
        self.review = dict(passed=True, note="Missing value established")

    def test_forced_abstention_not_credited_as_model_decision(self):
        for cause in ("invalid", "limit", "stalled"):
            self.record["steps"][0]["termination"] = cause
            with self.assertRaisesRegex(ValueError, "guard stop"):
                evaluate(self.case, self.record, self.review)

    def test_no_dispatch_in_explicit_stop(self):
        row = evaluate(self.case, self.record, self.review)
        summary = summarize([row])
        self.assertEqual(summary["accuracy"], 1)
        self.assertIsNone(summary["repeat_rate"])
        self.assertEqual(summary["mean_tools"], 0)

    def test_stop_notice_preserved_without_becoming_a_supported_answer(self):
        self.record["notice"] = "已检索内容未报告所需事实。"
        row = evaluate(self.case, self.record, self.review)
        self.assertEqual(row["notice"], self.record["notice"])
        self.assertEqual(row["cause"], "stop")
        self.assertNotEqual(row["status"], "sufficient")

    def test_conflict_notice_requires_valid_stop_for_credit(self):
        self.case.update(expect="conflict", group="conflict")
        self.record.update(status="conflict", notice="两处数字冲突，不能确定唯一结论。")
        self.record["steps"][0]["status"] = "conflict"
        row = evaluate(self.case, self.record, self.review)
        self.assertEqual(row["notice"], self.record["notice"])
        self.assertTrue(row["passed"])
        self.record["steps"][0]["termination"] = "stalled"
        with self.assertRaisesRegex(ValueError, "guard stop"):
            evaluate(self.case, self.record, self.review)

    def test_reject_truncated_or_mismatched_usage(self):
        self.record["usage"]["total_tokens"] += 5
        with self.assertRaisesRegex(ValueError, "Wrong usage"):
            validate(self.record, self.case)


if __name__ == "__main__":
    unittest.main()
