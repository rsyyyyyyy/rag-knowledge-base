import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from t3_assessment import prepare
from t3_assessment_v2 import evaluate_batch, units, upgrade, validate_text
from t3_tool_cases import CASES
from test_t3_assessment import child


class AssessmentV2Test(TestCase):
    def setUp(self):
        self.a = child("a", "The result was 21 units. " * 20)
        self.b = child("b", "The appendix gives details.")
        self.batch = SimpleNamespace(first=[self.a],reserve=[self.b],candidates=[self.a,self.b],
                                     query="What is the value?",keywords=["result"])
        self.headings = {"a":[("s","3 Results")]}
        self.families = {("a","p"):[dict(id=k,section="3 Results",preview=k) for k in ["a","b"]]}
        payload,handles = prepare("结果是多少", self.batch, self.headings)
        self.record = dict(payload=payload,handles=handles)
        self.prepared = upgrade(self.record,self.families)
        self.pred = dict(points=[dict(need="结果",state="supported",finding="21",refs=["E1.1"])],
                         sufficient=True,action="finish",targets=[],why="结果明确")

    def errors(self, **opts):
        return validate_text(json.dumps(dict(self.pred,**opts)),self.prepared)[1]

    def test_lossless_offsets_unicode_and_hyphen(self):
        text = ("短中文。 " + "A"*201 + " here col-\nlaborative agent.\n\n")*4
        parts = [text[a:b] for a,b in units(text)]
        self.assertEqual("".join(parts),text)
        self.assertLessEqual(max(map(len,parts)),220)
        self.assertEqual(list(units("")),[])
        self.record["payload"]["evidence"][0]["text"]="A"*204+" test col-\nlaborative "+"B"*80
        self.prepared=upgrade(self.record,self.families)
        self.assertFalse(self.errors(keywords=""))

    def test_back_reference_is_exact(self):
        for tag,(key,a,b) in self.prepared["offsets"].items():
            self.assertEqual(key,"E1")
            self.assertIn("["+tag+"] "+self.a["content"][a:b],self.prepared["payload"]["evidence"][0]["text"])
        self.assertNotIn("parent",self.record["payload"]["evidence"][0])
        self.assertFalse(self.errors())

    def test_seen_or_wrong_scope_is_not_an_unread_neighbor(self):
        self.families[("a","p")][1]["section"]="4 Discussion"
        self.families[("other","p")]=[dict(id="c",section="3 Results",preview="OUTSIDE")]
        updated=upgrade(self.record,self.families)
        self.assertFalse(updated["payload"]["evidence"][0]["expandable"])
        self.assertNotIn("OUTSIDE",json.dumps(updated["payload"]))

    def test_no_unread_preview_can_ground_a_claim(self):
        for invalid in ["C2","E1","V1","S1","E1.999"]:
            self.pred["points"][0]["refs"]=[invalid]
            self.assertIn("unknown_or_duplicate_ref",self.errors())

    def test_parent_selection_requires_an_eligible_source(self):
        p=self.pred["points"][0]
        p.update(state="partial")
        self.pred.update(sufficient=False,action="read_parent")
        self.assertFalse(self.errors(targets=["E1"]))
        self.assertIn("invalid_target",self.errors(targets=["C2"]))
        self.prepared=upgrade(self.record,{})
        self.assertIn("invalid_target",self.errors(targets=["E1"]))

    def test_repeated_or_invalid_search_is_blocked(self):
        self.pred.update(sufficient=False,action="search_evidence")
        self.pred["points"][0].update(state="missing",refs=[])
        self.assertTrue(self.errors())
        self.assertTrue(self.errors(query="Try another query", keywords=""))
        self.assertIn("repeated_search",self.errors(query=self.batch.query,keywords=["result"]))
        self.assertFalse(self.errors(query="Which numeric result?",keywords=["numeric"],targets=["S1"]))

    def test_invalid_finish_is_quarantined(self):
        client=Mock()
        self.pred["points"][0]["refs"]=["C2"]
        msg=SimpleNamespace(content=json.dumps(self.pred))
        call=client.chat.completions.create
        call.return_value=SimpleNamespace(choices=[SimpleNamespace(message=msg,finish_reason="stop")],
                                          model="test",usage=None)
        result=evaluate_batch(client,"test","结果是多少",self.batch,self.headings,self.families)
        self.assertIsNone(result["suggestion"])
        self.assertIn("unknown_or_duplicate_ref",result["errors"])
        call.assert_called_once()
        self.assertFalse({"tools","functions"} & set(call.call_args.kwargs))
        self.assertNotIn("offsets",call.call_args.kwargs["messages"][1]["content"])

    def test_balanced_and_disjoint_cases(self):
        self.assertEqual(len(CASES),32)
        self.assertEqual(len({c["question"] for c in CASES}),32)
        for action in ("read_candidates","read_parent","search_evidence","read_visual"):
            self.assertEqual(sum(c["action"]==action for c in CASES),8)
        for c in CASES:
            self.assertFalse(set(c["first"]) & set(c["reserve"]))
            if c["action"]=="read_parent":
                self.assertNotIn(c["held"],c["first"]+c["reserve"])
