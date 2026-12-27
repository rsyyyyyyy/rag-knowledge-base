import json
import sqlite3
from hashlib import sha256
from unittest import TestCase

from scoped_reading import ReadingUnavailable, bind_citations
from t3_sources import grounded_sources


class GroundedSourcesTest(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE active_indexes(doc_id, generation, version_id);
            INSERT INTO active_indexes VALUES ('a', 'g', 'v');
            CREATE TABLE source_ranges(chunk_id, generation, section_id, page_index);
            CREATE TABLE indexed_chunks(id, doc_id, generation, content, metadata);
            CREATE TABLE visual_manifests(doc_id, generation, version_id);
            INSERT INTO visual_manifests VALUES ('a', 'g', 'v');
            CREATE TABLE visual_objects(id, generation, page_index, kind, number, rect, format, content, label);
            INSERT INTO visual_objects VALUES
                ('o', 'g', 4, 'formula', '2', '[0.1,0.2,0.5,0.4]', 'math_text', 'x + y', 'Formula 2');
        """)
        self.names = {"a":"current.pdf"}
        self.visual = dict(doc_id="a", version_id="v", generation="g", object_id="o",
                           page_index=4, rects=[[.1,.2,.5,.4]], kind="formula", number="2")

    def text(self, chunk="c", page=1, value="abc def"):
        digest = sha256(value.encode()).hexdigest()
        meta = dict(text_sha256=digest)
        if page is not None:
            meta.update(page_index=page, source_map_json=json.dumps([dict(
                start=0, end=7, rect=[0,0,1,1], words=[
                    dict(mapped=True, start=0, end=3, rect=[.1,.5,.3,.6]),
                    dict(mapped=True, start=4, end=7, rect=[.31,.5,.5,.6])
                ])]))
        self.db.execute("INSERT INTO source_ranges VALUES (?, 'g', 's', ?)", (chunk,page))
        self.db.execute("INSERT INTO indexed_chunks VALUES (?, 'a', 'g', ?, ?)",
                        (chunk,value,json.dumps(meta)))
        return dict(id="a", document_version_id="v", version_id="v", index_generation="g",
                    section_id="s", filename="old.pdf", chunk_id=chunk, page_index=page,
                    text_sha256=digest, excerpt=value, excerpt_start=0, excerpt_end=len(value))

    def ground(self, citations, start=1):
        return grounded_sources(self.db, dict(citations=citations), self.names, start)

    def test_split_pages_deduplicate_and_bind_from_global_ids(self):
        a, b = self.text(), self.text("c2", page=2)
        sources, numbers = self.ground({"E3.2":[a,b], "E4.1":[b], "V1":[self.visual]},7)
        self.assertEqual(numbers, {"E3.2":[7,8], "E4.1":[8], "V1":[9]})
        self.assertEqual([s["page_index"] for s in sources],[1,2,4])
        self.assertEqual(sources[0]["filename"],"current.pdf")
        self.assertEqual(sources[0]["rects"],[(.1,.5,.5,.6)])
        self.assertFalse({"source_map","elements","_separator"} & sources[0].keys())
        self.assertEqual(sources[2]["object_label"],"公式 2")
        self.assertTrue(sources[2]["preview_outline"])
        self.assertIn("x + y",sources[2]["excerpt"])
        text, bound, _, stats = bind_citations("[ID:9] [ID:7] [ID:8]",sources,direct=False)
        self.assertEqual(stats["linked"],3)
        self.assertIn("#evidence-3", text)
        self.assertEqual(bound[0]["span_id"],"o")
        self.assertEqual(bound[1]["excerpt"],"abc def")

    def test_text_offsets_are_not_merged_across_missing_words(self):
        span = self.text()
        first = dict(span,excerpt="abc",excerpt_end=3)
        last = dict(span,excerpt="def",excerpt_start=4)
        sources, _ = self.ground({"E3.2":[last], "E1.1":[first]})
        self.assertEqual(sources[0]["rects"],[(.31,.5,.5,.6)])
        self.assertEqual(sources[1]["rects"],[(.1,.5,.3,.6)])
        self.assertEqual(len(bind_citations("[ID:1][ID:2]",sources,direct=False)[1]),2)

    def test_text_document_and_empty_result(self):
        self.assertEqual(self.ground({}),([],{}))
        span = self.text(page=None)
        span.pop("page_index")
        span["version_id"] = None
        sources, _ = self.ground({"E1.1":[span]})
        self.assertNotIn("page_index",sources[0])
        self.assertEqual(sources[0]["citation_precision"],"text")
        self.assertEqual(sources[0]["version_id"],"v")

    def test_prevent_unseen_stale_and_mismatched_evidence(self):
        span = self.text()
        for change in (dict(id="other"),dict(document_version_id="old"),dict(index_generation="stale"),
                       dict(excerpt="changed"),dict(page_index=0),dict(section_id="other")):
            with self.subTest(change=change), self.assertRaises(ReadingUnavailable):
                self.ground({"E1.1":[dict(span,**change)]})
        for change in (dict(doc_id="other"),dict(generation="old"),dict(object_id="other"),
                       dict(rects=[[0,0,1,1]]),dict(number="3")):
            with self.subTest(change=change), self.assertRaises(ReadingUnavailable):
                self.ground({"V1":[dict(self.visual,**change)]})
        self.db.execute("UPDATE active_indexes SET generation='new'")
        for citations in ({"V1":[self.visual]}, {"E1.1":[span]}):
            with self.assertRaises(ReadingUnavailable):
                self.ground(citations)
