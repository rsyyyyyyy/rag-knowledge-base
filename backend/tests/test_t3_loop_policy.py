"""Synthetic loop histories, no model or database access."""
from unittest import TestCase

from t3_loop_policy import Guard, Limits


class PolicyTest(TestCase):
    def test_repeated_target_or_partial_reuse_blocked(self):
        g = Guard()
        g.record("read_candidates", ("child", "other"))
        self.assertEqual(g.check("read_candidates", ("other", "new")), "duplicate_target")
        self.assertEqual(g.check("read_parent", ("p", "p")), "invalid_target")
        self.assertIsNone(g.check("read_parent", ("p",)))
        g.record("read_parent", ("p",))
        self.assertEqual(g.check("read_parent", ("p",)), "duplicate_target")
        self.assertIsNone(g.check("read_visual", ("p",)))
        self.assertEqual(g.check("delete", ("child",)), "invalid_action")
        self.assertEqual(g.steps, 2)

    def test_exact_search_requires_same_scope(self):
        g = Guard()
        g.record("search_evidence", ("v1","s1"), query="NDCG@10: how high?")
        self.assertEqual(g.check("search_evidence", ("v1","s1"), query="NDCG １０ how HIGH"),
                         "duplicate_search")
        for key in [("v1","s2"),("v2","s1")]:
            self.assertIsNone(g.check("search_evidence", key, query="ndcg 10 how high"))
        self.assertIsNone(g.check("search_evidence", ("v1","s1"), query="NDCG@100 how high"))
        self.assertEqual(g.check("search_evidence", (), query="???"), "invalid_query")

    def test_semantic_guard_requires_same_gap_numbers_and_valid_vectors(self):
        g = Guard()
        g.record("search_evidence", ("v1",), query="alpha 3.1 total score", gap="对照组", vector=[1,0])
        g.observe(True)
        opts = dict(query="total alpha 3.1 score", gap="对照组", vector=[12,.3])
        self.assertEqual(g.check("search_evidence", ("v1",), **opts), "similar_search")
        for changes in (dict(gap="实验组"), dict(gap=""), dict(query="total alpha 3.2 score"),
                        dict(query="benchmark details 3.1"), dict(vector=None), dict(vector=[0,0]),
                        dict(vector=[1,2,3]), dict(vector=[0,1]), dict(vector=[float("nan"),0])):
            self.assertIsNone(g.check("search_evidence", ("v1",), **dict(opts, **changes)))

    def test_no_gain_uses_last_search_not_later_read(self):
        g = Guard()
        g.record("search_evidence", ("v1",), query="cost in hours", gap="总时间", vector=[1,0])
        g.observe(False)
        g.record("read_visual", ("V",))
        g.observe(True)
        self.assertEqual(g.stalls, 0)
        self.assertEqual(g.check("search_evidence", ("v1",), query="total effort", gap="总时间",
                                 vector=[1,0]), "similar_search")
        self.assertIsNone(g.check("search_evidence", ("v1",), query="total effort", gap="总时间",
                                  vector=[0,1]))

    def test_independent_budgets_and_step_limit(self):
        g = Guard(Limits(max_steps=3,max_searches=1,max_visuals=1))
        g.record("search_evidence", ("v",), query="average costs")
        g.record("read_visual", ("V1",))
        self.assertIsNone(g.terminal())
        self.assertEqual(g.check("search_evidence", ("v",), query="other"), "search_budget")
        self.assertEqual(g.check("read_visual", ("V2",)), "visual_budget")
        self.assertIsNone(g.check("read_candidates", ("child",)))
        g.record("read_candidates", ("child",))
        self.assertEqual(g.terminal(), "budget_exceeded")
        self.assertEqual(g.check("read_parent", ("p",)), "budget_exceeded")
        self.assertEqual((g.steps, g.searches, g.visuals), (3,1,1))

    def test_consecutive_invalid_or_stalled(self):
        g = Guard()
        g.reject()
        self.assertIsNone(g.terminal())
        g.record("read_parent", ("p",))
        g.observe(False)
        self.assertEqual(g.invalid, 0)
        self.assertIsNone(g.terminal())
        g.record("read_visual", ("v",))
        g.observe(False)
        self.assertEqual(g.terminal(), "exhausted")
        g = Guard()
        g.reject()
        g.reject()
        self.assertEqual(g.terminal(), "exhausted")
        self.assertEqual(g.steps, 0)
