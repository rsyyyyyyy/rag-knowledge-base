import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import test_t3_supplement as fixtures
import t3_expansion as tools
from t3_visual_marks import _stacks


def search():
    return dict(fixtures.proposal("search_evidence","S1"),
                query="Example measurements from reported evaluation results",
                keywords=["example","measurements"])


def hit():
    return dict(document_id="a",child_id="b2",generation="g",version_id="v",section_id="s",
                parent_block_id="p",content="BCD\nexample")


def answer():
    return dict(reference=dict(status="not_needed",label="",basis=""),
                points=[dict(need="数值",scope="matched",state="supported",
                             finding="约 5",refs=["V1"])],
                sufficient=True,action="finish",why="柱高")


class ExpansionTest(TestCase):
    def setUp(self):
        self.fx = fixtures.PoolTest()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.db = self.fx.db
        self.pool = self.fx.pool

    def visual(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)/"figure.pdf"
        path.write_bytes(b"example")
        digest = sha256(path.read_bytes()).hexdigest()
        self.db.executescript("""
            CREATE TABLE document_versions(doc_id,version_id,path,size);
            ALTER TABLE visual_objects ADD rect DEFAULT '[0.1,0.2,0.4,0.5]';
            ALTER TABLE visual_objects ADD format DEFAULT 'text';
            ALTER TABLE visual_objects ADD content DEFAULT 'axis label';
            ALTER TABLE visual_objects ADD label DEFAULT 'legend';
            ALTER TABLE visual_objects ADD estimated DEFAULT 0;
            UPDATE visual_objects SET kind='formula';
        """)
        self.db.execute("INSERT INTO document_versions VALUES('a',?,?,7)",(digest,str(path)))
        for table in ("active_indexes","document_sections"):
            self.db.execute(f"UPDATE {table} SET version_id=?",(digest,))
        self.pool = self.fx.create()
        self.pool.execute(self.db,fixtures.proposal())
        self.decision = fixtures.proposal("read_visual","V1")
        return path

    def test_fresh_lookup_dedup_and_no_visibility_of_unread(self):
        h = hit()
        reserve = dict(h,child_id="b3",content="omega")
        prior = tools.merge_hits(self.pool,self.db,search(),[h,reserve],limit=1)
        self.assertEqual(prior["event"]["added"],["E2"])
        self.assertEqual(self.pool.locate(self.db,"E2.2")[0]["excerpt"],"example")
        self.assertEqual(self.pool.current["payload"]["candidates"][0]["id"],"C3")
        self.assertNotIn("omega",json.dumps(self.pool.current["payload"]["evidence"]))

    def test_bad_hit_and_section_no_mutation(self):
        for bad in [dict(hit(),content="fake"),dict(hit(),version_id="stale"),
                    dict(hit(),child_id="bad",section_id="outside",content="secret")]:
            with self.assertRaises(ValueError):
                tools.merge_hits(self.pool,self.db,search(),[bad])
        with self.assertRaises(ValueError):
            tools.research(self.pool,self.db,None,dict(search(),targets=[]),section_hint={"id":"S9"})
        self.assertFalse(self.pool.history)

    @patch("t3_expansion.search_variants",return_value=({"combined":[]},{}))
    def test_no_evidence_no_call(self,lookup):
        client = Mock()
        review = tools.expand_once(self.pool,self.db,dict(decision=search()),client,"model",index=Mock())
        self.assertEqual(review["errors"],["no_new_evidence"])
        lookup.assert_called_once()
        self.assertFalse(client.mock_calls)
        self.assertFalse(self.pool.history)

    @patch("t3_expansion.search_variants",return_value=({"combined":[hit()]},{}))
    @patch("t3_expansion.assess")
    def test_search_fresh_review_does_not_execute_followup(self,assess,lookup):
        d = fixtures.proposal("read_parent","E2")
        assess.return_value = dict(errors=[],decision=d,usage={})
        result = tools.expand_once(self.pool,self.db,dict(decision=search()),Mock(),"model",index=Mock())
        self.assertEqual(result["suggestion"],d)
        self.assertEqual(len(self.pool.history),1)
        self.assertEqual(list(self.pool.blocks),["E1","E2"])
        lookup.assert_called_once()
        assess.assert_called_once()

    @patch("visual_reading._jpeg",return_value=b"jpeg")
    def test_crop_is_local_and_references_round_trip(self,crop):
        path = self.visual()
        step = tools.read_visual(self.pool,self.db,self.decision,path.parent)
        crop.assert_called_once_with(path,1,[.1,.2,.4,.5])
        self.assertNotIn(str(path),str(step["after"]["payload"]))
        self.assertEqual(self.pool.locate(self.db,"V1")[0]["rects"],[[.1,.2,.4,.5]])
        self.assertEqual(step["after"]["payload"]["visuals"],[])
        with self.assertRaises(ValueError):
            tools.read_visual(self.pool,self.db,self.decision,path.parent)
        self.assertEqual(crop.call_count,1)
        with self.assertRaises(ValueError):
            tools.assess(Mock(),"model",step["after"])

    @patch("visual_reading._jpeg")
    def test_wrong_path_bytes_link_and_bad_id_fail_closed(self,crop):
        path = self.visual()
        for decision,folder in [(dict(self.decision,targets=["V9"]),path.parent),
                                (self.decision,path.parent.parent)]:
            with self.assertRaises(ValueError):
                tools.read_visual(self.pool,self.db,decision,folder)
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            tools.read_visual(self.pool,self.db,self.decision,path.parent)
        path.write_bytes(b"example")
        self.db.execute("DELETE FROM block_visual_links")
        with self.assertRaises(ValueError):
            tools.read_visual(self.pool,self.db,self.decision,path.parent)
        crop.assert_not_called()
        self.assertFalse(self.pool.opened)

    @patch("visual_reading._jpeg",return_value=b"jpeg")
    def test_visual_followup_is_a_suggestion_only(self,crop):
        path = self.visual()
        client = Mock()
        d = answer()
        d["reference"]["status"] = "unresolved"
        d["points"][0]["state"] = "partial"
        d.update(action="continue",sufficient=False)
        choice = SimpleNamespace(finish_reason="stop",message=SimpleNamespace(content=json.dumps(d)))
        api = client.chat.completions.create
        api.return_value = SimpleNamespace(choices=[choice],usage=None,model="test")
        result = tools.expand_once(self.pool,self.db,dict(suggestion=self.decision),client,"test",
                                   uploads=path.parent)
        self.assertEqual(result["errors"],[])
        self.assertEqual(result["suggestion"]["action"],"continue")
        self.assertIn("V1",result["citations"])
        self.assertNotIn(str(path),str(api.call_args))
        self.assertIn("data:image/jpeg;base64",str(api.call_args))
        api.assert_called_once()
        crop.assert_called_once()

    def test_review_needs_support(self):
        view = dict(offsets={},payload=dict(read_objects=[dict(id="V1",content="legend")],evidence=[]))
        check = lambda d: tools.validate_review(json.dumps(d),view)[1]
        self.assertFalse(check(answer()))
        for bad in [dict(answer(),action="continue"),
                    dict(answer(),reference=dict(status="unresolved",label="",basis="")),
                    dict(answer(),reference=dict(status="identified",label="x",basis="invented")),
                    dict(answer(),points=[dict(answer()["points"][0],refs=["V2"])])]:
            self.assertTrue(check(bad))

    def test_separate_panel_colors(self):
        def bar(x,y,c):
            return dict(fill=True,x0=x,x1=x+3,width=3,top=y,height=3,bottom=y+3,non_stroking_color=c)
        red,blue,green = (1,0,0),(0,0,1),(0,1,0)
        region = SimpleNamespace(rects=[bar(0,3,red),bar(0,6,blue),bar(6,0,red),bar(6,3,green),
                                        bar(6,6,blue),bar(12,4,red),bar(12,30,green)])
        self.assertEqual(_stacks(region),[[1.5,"#0000ff","#ff0000"],
                                           [7.5,"#0000ff","#00ff00","#ff0000"]])
