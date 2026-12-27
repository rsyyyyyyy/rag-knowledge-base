import json
from unittest import TestCase
from unittest.mock import Mock, patch
from contextlib import nullcontext

from fastapi import FastAPI
from fastapi.testclient import TestClient

from graph_qa import create_graph_qa_router


def fixture():
    aliases = {"v2": ("dataset", "MIntRec 2.0"), "v1": ("dataset", "MIntRec"),
               "ood": ("dataset", "MIntRec2.0-OOD"), "bert": ("method", "BERT"),
               "topic": ("topic", "多模态意图识别"), "problem": ("problem", "模态缺失")}

    def link(owner, key, kind="uses", label="使用"):
        return dict(id=owner + key, source=owner, target=key, kind=kind, label=label,
                    proof=dict(id=owner, filename=owner + ".pdf", excerpt=label + aliases[key][1],
                               chunk_id=owner + key, page_index=5, rects=[[.1, .1, .4, .2]]))

    return dict(
        papers=[dict(id=x, title=x, filename=x+".pdf") for x in ("CDPR", "AML", "CSV", "XYZ")],
        edges=[dict(id="citation", kind="citation", **{"from": "AML", "to": "CDPR"},
                    proof=dict(id="AML", filename="AML.pdf", chunk_id="ref", excerpt="CDPR", page_index=8))],
        entities=[dict(id=k, kind=v[0], label=v[1]) for k, v in aliases.items()],
        links=[link("CDPR", "v2"), link("AML", "v2"), link("AML", "ood"),
               link("CSV", "v2", "mentions", "提及"), link("XYZ", "v1"),
               link("CDPR", "bert"), link("AML", "bert", "compares", "基线对比"),
               link("CDPR", "topic", "studies", "研究方向"), link("AML", "topic", "studies", "研究方向"),
               link("CDPR", "problem", "addresses", "研究问题")],
    )


class GraphQaTests(TestCase):
    def setUp(self):
        self.factory = Mock()
        self.factory.return_value = nullcontext()
        # Never contact a model or modify the user's catalog.
        self.data = fixture()
        self.discover = self.enterContext(patch("graph_qa.discover", return_value=self.data))
        self.complete = self.enterContext(patch("graph_qa.complete"))
        app = FastAPI()
        app.include_router(create_graph_qa_router(None, self.factory, lambda: "fixture"))
        self.client = TestClient(app)

    def ask(self, q, **kwargs):
        response = self.client.post("/api/research/graph/ask", json={"question": q, **kwargs})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_scope_specific_versions_usages_and_mentions(self):
        result = self.ask("哪些论文使用了MIntRec2.0数据集？", document_ids=["CDPR", "AML", "CSV", "XYZ"])
        self.assertEqual(self.discover.call_args.args[1].document_ids, ["CDPR", "AML", "CSV", "XYZ"])
        self.assertEqual(set(result["node_ids"]), {"CDPR", "AML", "v2"})
        self.assertEqual(set(result["link_ids"]), {"CDPRv2", "AMLv2"})
        self.assertEqual([s["citation_number"] for s in result["sources"]], [1, 2])
        self.assertEqual(result["sources"][1]["rects"], [[.1, .1, .4, .2]])
        self.assertIn("[2]", result["answer"])
        self.assertIn("CSV", self.ask("哪些论文提到了 MIntRec 2.0")["answer"])
        self.assertEqual(self.ask("使用 MIntRec2.0-OOD 的论文")["link_ids"], ["AMLood"])
        self.assertFalse(self.ask("哪些论文使用了 MIntRec 3.0？", ai=True)["sources"])
        self.factory.assert_not_called()

    def test_focus_and_shared_queries(self):
        self.assertEqual(self.ask("哪些论文引用了 CDPR？")["node_ids"], ["AML", "CDPR"])
        self.assertFalse(self.ask("CDPR 引用了谁？")["sources"])
        self.assertEqual(self.ask("这些论文用了哪些方法？", focus_id="v2")["link_ids"], ["CDPRv2", "CDPRbert"])
        self.assertEqual(set(self.ask("有哪些共同研究方向？")["node_ids"]), {"AML", "CDPR", "topic"})
        self.assertEqual(set(self.ask("有哪些共同研究方向？", focus_id="AML")["node_ids"]),
                         {"AML", "CDPR", "topic"})
        self.assertFalse(self.ask("论文有哪些局限？", focus_id="v2")["sources"])
        self.assertFalse(self.ask("用了什么方法", focus_id="removed")["node_ids"])
        self.assertEqual(self.ask("AML 对比了哪个基线？")["link_ids"], ["AMLbert"])

    def test_incoming_and_outgoing_queries_do_not_mix_sources(self):
        self.data["edges"].append({"id": "second", "from": "CDPR", "to": "XYZ", "kind": "citation",
                                   "proof": {"id": "CDPR", "excerpt": "XYZ", "page_index": 5}})
        for question in ("CDPR 的后续引用有哪些？", "CDPR 的被引论文", "哪些文章引用了 CDPR？",
                         "Which papers cite CDPR?"):
            self.assertEqual(self.ask(question)["link_ids"], ["citation"])
        self.assertEqual(self.ask("CDPR 参考文献有哪些？")["link_ids"], ["second"])
        for q in ("CDPR 参考了哪些论文？", "CDPR 参考过谁？", "Which works did CDPR reference?"):
            self.assertEqual(self.ask(q, ai=True)["link_ids"], ["second"])
        for q in ("谁参考了 CDPR？", "哪些论文参考过 CDPR？", "CDPR 被哪些文献引用？"):
            self.assertEqual(self.ask(q)["link_ids"], ["citation"])
        self.assertFalse(self.ask("谁引用了 UnknownNet？")["sources"])
        self.factory.assert_not_called()

    def test_common_references_and_witnesses_require_two_edges(self):
        self.assertFalse(self.ask("CDPR 和 AML 的共同参考文献")["link_ids"])
        for source in ("CDPR", "AML"):
            self.data["edges"].append({"id": source + "-XYZ", "from": source, "to": "XYZ",
                                       "kind": "citation", "proof": {"id": source, "excerpt": "XYZ"}})
        self.assertEqual(set(self.ask("CDPR 和 AML 共同参考了哪些论文？")["link_ids"]),
                         {"CDPR-XYZ", "AML-XYZ"})
        self.assertEqual(set(self.ask("XYZ 与 CDPR 有哪些共同被引？")["link_ids"]),
                         {"citation", "AML-XYZ"})

    def test_method_with_same_name_as_paper_does_not_hide_other_methods(self):
        self.data["entities"].append(dict(id="method", label="CDPR", kind="method"))
        self.data["links"].append(dict(id="self", source="CDPR", target="method", kind="uses",
                                       label="本文提出", proof={"id": "CDPR", "excerpt": "our method"}))
        self.assertEqual(set(self.ask("CDPR 的技术方法有哪些？")["link_ids"]), {"CDPRbert", "self"})

    def test_author_queries_match_roles_on_the_requested_paper(self):
        for doc, name, label, roles in [
            ("CDPR", "Lin", "第一作者", ["first"]),
            ("CDPR", "Yu", "共同第一作者", ["co_first"]),
            ("CDPR", "Chen", "通讯作者", ["corresponding"]),
            ("CDPR", "Zhou", "署名作者", []),
            ("AML", "Chen", "署名作者", []),
        ]:
            if not any(e["id"] == name for e in self.data["entities"]):
                self.data["entities"].append(dict(id=name, label=name, kind="author"))
            self.data["links"].append(dict(id=doc+name, source=doc, target=name, label=label,
                                           kind="authored", author_roles=roles))
        result = self.ask("CDPR 的通讯作者是谁？")
        self.assertEqual(result["link_ids"], ["CDPRChen"])
        self.assertIn("CDPR · 通讯作者 · Chen （元数据匹配）", result["answer"])
        self.assertEqual(self.ask("AML 的通讯作者是谁？")["link_ids"], [])
        for question in ("第一作者是谁？", "一作是谁？"):
            self.assertEqual(self.ask(question, focus_id="CDPR")["link_ids"], ["CDPRLin", "CDPRYu"])
        self.assertEqual(self.ask("CDPR 的共同第一作者是谁？")["link_ids"], ["CDPRYu"])
        self.assertEqual(self.ask("CDPR 的作者有哪些？")["link_ids"],
                         ["CDPRLin", "CDPRYu", "CDPRChen", "CDPRZhou"])
        self.assertEqual(self.ask("CDPR 和 AML 的共同作者")["link_ids"], ["CDPRChen", "AMLChen"])

    def test_dual_author_role_keeps_one_link_and_its_source(self):
        self.data["entities"].append(dict(id="lin", label="Lin", kind="author"))
        self.data["links"].append(dict(id="byline", source="CDPR", target="lin", kind="authored",
                                       label="第一作者、通讯作者", author_roles=["first", "corresponding"],
                                       proof=dict(id="CDPR", excerpt="Corresponding author: Lin", page_index=0)))
        result = self.ask("CDPR 的一作和通讯作者分别是谁？")
        self.assertEqual(result["link_ids"], ["byline"])
        self.assertIn("第一作者、通讯作者 · Lin [1]", result["answer"])
        self.assertEqual(result["sources"][0]["page_index"], 0)
        self.factory.assert_not_called()

    def test_pair_question_only_selects_shared_roles_and_verified_direct_edges(self):
        result = self.ask("CDPR 和 AML 有什么关系？")
        self.assertEqual(set(result["link_ids"]), {"citation", "CDPRv2", "AMLv2", "CDPRtopic", "AMLtopic"})
        self.assertNotIn("BERT", result["answer"])
        self.assertNotIn("OOD", result["answer"])
        self.assertEqual(self.ask("XYZ 和 AML 的共同点？")["link_ids"], [])
        edge = {"id": "pair1", "from": "CDPR", "to": "AML", "kind": "compares",
                "details": ["直接比较"], "examples": [self.data["links"][0]["proof"]]}
        self.data["edges"].append(edge)
        self.assertNotIn("pair1", self.ask("这两篇有何关联？")["link_ids"])
        edge["examples"].append(self.data["links"][1]["proof"])
        verified = self.ask("这两篇有何关联？")
        self.assertIn("pair1", verified["link_ids"])
        self.assertIn("AI 提炼", verified["answer"])

    def test_verified_cached_notes_only_highlight_real_nodes_and_edges(self):
        proof = dict(id="AML", filename="AML.pdf", chunk_id="last", page_index=9,
                     excerpt="Our data is limited to two domains.")
        self.data["insights"] = {
            "AML": [
                dict(kind="limitation", text="数据只涉及两个领域。", proof=proof),
                dict(kind="result", text="不应出现在局限中", proof=proof),
            ],
            "CDPR": [dict(kind="limitation", text="错误归属", proof=proof)],
        }
        result = self.ask("这些研究有哪些局限？", focus_id="v2")
        self.assertEqual(result["link_ids"], ["AMLv2"])
        self.assertEqual(set(result["node_ids"]), {"v2", "AML"})
        self.assertIn("数据只涉及两个领域。 [2]", result["answer"])
        self.assertNotIn("不应", result["answer"])
        self.assertNotIn("错误归属", result["answer"])
        note = self.ask("AML 的研究有哪些局限？")
        self.assertEqual(note["node_ids"], ["AML"])
        self.assertEqual(note["link_ids"], [])
        self.assertEqual(note["sources"][0]["page_index"], 9)
        self.assertEqual(self.ask("哪些论文使用了 Imaginary 数据集？")["link_ids"], [])

    def test_question_uses_edge_text_and_highlights_exactly_once(self):
        edge = self.data["links"][-1]
        edge.update(question="缺少输入模态时，如何识别说话人的意图？", question_origin="insight")
        self.data["insights"] = {"CDPR": [dict(kind="problem", text=edge["question"], proof=edge["proof"])]}
        result = self.ask("每篇论文分别研究什么问题？")
        self.assertEqual(result["answer"].count(edge["question"]), 1)
        self.assertEqual(result["link_ids"], ["CDPRproblem"])
        self.assertEqual(set(result["node_ids"]), {"CDPR", "problem"})
        self.assertEqual(len(result["sources"]), 1)

    def test_ai_only_returns_cited_known_sources(self):
        self.complete.return_value = json.dumps({"claims": [
            {"text": "AML 使用了该数据集。", "evidence": [2]},
            {"text": "可尝试扩展数据。", "evidence": [2], "hypothesis": True}]})
        result = self.ask("哪些论文使用 MIntRec2.0", ai=True)
        self.complete.assert_called_once()
        self.assertNotIn("XYZ", self.complete.call_args.args[2][1]["content"])
        self.assertEqual(result["mode"], "ai")
        self.assertEqual(result["answer"].count("[1]"), 2)
        self.assertIn("待验证", result["answer"])
        self.assertEqual(result["node_ids"], ["AML", "v2"])
        self.assertEqual(result["link_ids"], ["AMLv2"])
        self.assertEqual([s["id"] for s in result["sources"]], ["AML"])

    def test_bad_citations_and_provider_failure_use_local_results(self):
        self.complete.side_effect = [
            '{"claims":[{"text":"伪造依据","evidence":[99]}]}',
            '{"claims":[{"text":"正确率高达 99.5%","evidence":[1]}]}',
            RuntimeError("private-provider-error")]
        for _ in range(3):
            result = self.ask("比较 MIntRec 2.0 上的性能", ai=True)
            self.assertEqual(result["mode"], "local")
            self.assertIn("本地", result["warning"])
            self.assertNotIn("private-provider-error", str(result))
            self.assertNotIn("伪造依据", result["answer"])
            self.assertIn("排名", result["answer"])

    def test_empty_input_and_unavailable_sources(self):
        self.assertEqual(self.client.post("/api/research/graph/ask", json={"question": " "}).status_code, 422)
        self.data["links"][0]["proof"]["id"] = "unknown"
        self.data["links"][1].pop("proof")
        result = self.ask("使用 MIntRec 2.0 的论文", ai=True)
        self.assertFalse(result["link_ids"])
        self.assertEqual(result["mode"], "local")
        self.factory.assert_not_called()
