import json
import sqlite3
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from test_t3_assessment import child
from t3_supplement import EvidencePool, subtract, _numbered


def proposal(action="read_candidates", target="C2"):
    return dict(points=[dict(need="缺失条件", scope="na", state="missing",
                             finding="未见相关信息", refs=[])],
                sufficient=False, action=action, targets=[target],
                query="", keywords=[], why="检查缺失条件")


class IntervalsTest(TestCase):
    def test_nested_unsorted_adjacent_and_disjoint(self):
        self.assertEqual(list(subtract(3,30,[(20,23),(6,8),(7,14),(13,14),(14,18),(28,90)])),
                         [(3,6),(18,20),(23,28)])
        self.assertEqual(list(subtract(6,8,[(5,10)])),[])
        self.assertEqual(list(subtract(6,8,[(3,6),(8,12)])),[(6,8)])

    def test_content_retains_location_and_document_identity(self):
        a = dict(doc_id="A",generation="v",version_id="1",section_id="S",
                 start_char=10,end_char=15,content="value")
        blocks = dict(E1=a,E2=dict(a,start_char=50,end_char=55),
                      E3=dict(a,doc_id="B"),E4=dict(a,generation="other"),
                      E5=dict(a,section_id="other"))
        rendered, _, _, dup = _numbered(blocks)
        self.assertEqual(dup, {"E2":"E1"})
        self.assertEqual(list(rendered),["E1","E3","E4","E5"])

    def test_split_piece_never_points_across_an_occupied_gap(self):
        b = dict(doc_id="a",version_id="v",generation="g",section_id="s")
        blocks = {"E1":dict(b,start_char=2,end_char=5,content="abc"),
                  "E2":dict(b,start_char=0,end_char=7,content="字😀abc样例")}
        text,offsets,parts,_ = _numbered(blocks)
        self.assertEqual(parts["E2"],[(0,2),(5,7)])
        self.assertNotIn("E2.1",offsets)
        self.assertEqual(text["E2"],"[E2.2] 字😀\n[E2.3] 样例")


class PoolTest(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE active_indexes(doc_id, generation, version_id);
            INSERT INTO active_indexes VALUES('a','g','v');
            CREATE TABLE document_sections(id,doc_id,generation,version_id,title);
            INSERT INTO document_sections VALUES('s','a','g','v','3 Results');
            INSERT INTO document_sections VALUES('outside','a','g','v','4 Appendix');
            CREATE TABLE reading_blocks(id,generation,section_id,parent_block_id,position,
              start_char,end_char,page_start,page_end,content);
            INSERT INTO reading_blocks VALUES('b1','g','s','p',0,0,9,0,0,'Alpha BCD');
            INSERT INTO reading_blocks VALUES('b2','g','s','p',1,6,17,0,1,'BCD'||char(10)||'example');
            INSERT INTO reading_blocks VALUES('b3','g','s','p',2,18,23,1,1,'omega');
            INSERT INTO reading_blocks VALUES('bad','g','outside','p',3,24,30,2,2,'secret');
            CREATE TABLE indexed_chunks(id,generation,content,metadata);
            INSERT INTO indexed_chunks VALUES('x','g','Alpha BCD','{"version_id":"v","page_index":0}');
            INSERT INTO indexed_chunks VALUES('y','g','example','{"version_id":"v","page_index":1}');
            INSERT INTO indexed_chunks VALUES('z','g','omega','{"version_id":"v","page_index":1}');
            CREATE TABLE block_source_spans(block_id,chunk_id,block_start,block_end,source_start);
            INSERT INTO block_source_spans VALUES('b1','x',0,9,0), ('b2','x',0,3,6),
              ('b2','y',4,11,0), ('b3','z',0,5,0);
            CREATE TABLE visual_objects(id,generation,kind,number,page_index);
            INSERT INTO visual_objects VALUES('oc','g','table','2',1);
            CREATE TABLE block_visual_links(block_id,object_id);
            INSERT INTO block_visual_links VALUES('b2','oc'),('b3','oc');
        """)
        self.a = child("b1","Alpha BCD")
        self.b = child("b2","BCD\nexample")
        self.batch = SimpleNamespace(first=[self.a],reserve=[self.b],candidates=[self.a,self.b],
                                     query="What is the example?",keywords=["example"])
        self.pool = self.create()

    def create(self,**opts):
        return EvidencePool.from_batch(self.db,"例子是什么",self.batch,{"a":[("s","3 Results")]},**opts)

    def test_candidate_then_parent_keep_old_offsets_and_filter_seen(self):
        pool = self.pool
        first = pool.locate(self.db,"E1.1")
        self.db.execute("PRAGMA query_only=ON")
        step = pool.execute(self.db,proposal())
        self.assertEqual(step["event"]["added"],["E2"])
        self.assertEqual(step["after"]["payload"]["candidates"],[])
        self.assertEqual(step["after"]["offsets"]["E2.2"],["E2",3,11])
        self.assertEqual(pool.locate(self.db,"E2.2")[0]["page_index"],1)
        self.assertEqual(pool.locate(self.db,"E2.2")[0]["excerpt"],"example")
        with self.assertRaises(ValueError):
            pool.execute(self.db,proposal())
        step2 = pool.execute(self.db,proposal("read_parent","E2"))
        self.assertEqual(step2["event"]["added"],["E3"])
        self.assertEqual(len(pool.history),2)
        self.assertEqual(pool.locate(self.db,"E1.1"),first)
        self.assertEqual(pool.locate(self.db,"E2.2")[0]["excerpt"],"example")
        self.assertFalse(pool.current["payload"]["parent_hints"])
        self.assertEqual(pool.current["payload"]["visuals"][0]["linked"],["E2","E3"])
        with self.assertRaises(ValueError):
            pool.execute(self.db,proposal("read_parent","E1"))

    def test_multiple_pages_and_out_of_order_neighbor(self):
        self.batch.first,self.batch.reserve = [self.b],[self.a]
        pool = self.create()
        self.assertEqual([s["page_index"] for s in pool.locate(self.db,"E1.1")],[0,1])
        step = pool.execute(self.db,proposal("read_parent","E1"))
        self.assertEqual(step["selected_ids"],["b1","b2","b3"])
        self.assertEqual(step["after"]["offsets"]["E2.2"],["E2",0,6])
        self.assertNotIn("secret",json.dumps(step["after"]["payload"]))

    def test_no_other_tools_or_foreign_ids(self):
        for act,ref in [("read_visual","V1"),("read_candidates","C9"),
                        ("read_parent","C2"),("search_evidence","S1")]:
            with self.assertRaises(ValueError):
                self.pool.execute(self.db,proposal(act,ref))
        self.pool.handles["C2"] = ["a","bad","p"]
        with self.assertRaises(ValueError):
            self.pool.execute(self.db,proposal())
        self.assertFalse(self.pool.history)
        self.assertEqual(list(self.pool.blocks),["E1"])

    def test_stale_versions_and_source_mismatch(self):
        self.db.execute("UPDATE indexed_chunks SET content='changed'")
        with self.assertRaises(ValueError):
            self.pool.locate(self.db,"E1.1")
        self.db.execute("UPDATE active_indexes SET version_id='new'")
        with self.assertRaises(LookupError):
            self.pool.execute(self.db,proposal())
        self.assertFalse(self.pool.history)

    def test_budget_is_atomic(self):
        pool = self.create(max_children=2)
        with self.assertRaises(ValueError):
            pool.execute(self.db,proposal("read_parent","E1"))
        self.assertFalse(pool.history)
        self.assertEqual(list(pool.blocks),["E1"])

    def test_one_call_no_auto_followup(self):
        client = Mock()
        call = client.chat.completions.create
        msg = SimpleNamespace(content=json.dumps(proposal("read_parent","E2")))
        call.return_value = SimpleNamespace(choices=[SimpleNamespace(message=msg,finish_reason="stop")],
                                             model="test",usage=None)
        result = self.pool.supplement_once(self.db,proposal(),client,"test")
        call.assert_called_once()
        self.assertNotIn("tools",call.call_args.kwargs)
        self.assertEqual(result["suggestion"]["action"],"read_parent")
        self.assertEqual(list(self.pool.blocks),["E1","E2"])
        body = json.loads(call.call_args.kwargs["messages"][1]["content"])
        self.assertNotIn("offsets",body)
        self.assertNotIn("handles",body)
        self.assertNotIn("omega",json.dumps(body))
