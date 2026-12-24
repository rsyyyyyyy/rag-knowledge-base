import hashlib
import json
import sqlite3
from unittest import TestCase

from document_structure import initialize_structure, replace_sections
from hierarchy import install, installed, read_block, resolve_span, token_count, windows


class HierarchyTest(TestCase):
    def setUp(self):
        self.db = db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE active_indexes(doc_id TEXT PRIMARY KEY, version_id TEXT, generation TEXT);
            CREATE TABLE indexed_chunks(id TEXT PRIMARY KEY,generation TEXT,content TEXT,metadata TEXT);
        """)
        initialize_structure(db)
        self.publish("gen1")
        self.assertFalse(installed(db))
        install(db)

    def publish(self, gen):
        rows = []
        for i, text in enumerate(["same text same text", "Next page", "More information"]):
            rect = [0, .2, 1, .3]
            line = dict(start=0, end=len(text), rect=rect, words=[])
            if i == 0:
                line["words"] = [
                    dict(start=0, end=9, mapped=True, rect=[0,.2,.4,.3]),
                    dict(start=10, end=19, mapped=True, rect=[.5,.2,1,.3])]
            meta = dict(section_heading="3 Methods" if i < 2 else "3.1 Training",
                        page_index=i, version_id="v", source_map_json=json.dumps([line]),
                        text_sha256=hashlib.sha256(text.encode()).hexdigest())
            rows.append((gen+str(i), text, meta))
            self.db.execute("INSERT INTO indexed_chunks VALUES (?,?,?,?)",
                            (rows[-1][0], gen, text, json.dumps(meta)))
        replace_sections(self.db, "doc", "v", gen, rows)
        self.db.execute("INSERT OR REPLACE INTO active_indexes VALUES ('doc','v',?)", (gen,))

    def child(self):
        return self.db.execute("""SELECT id FROM reading_blocks
            WHERE parent_block_id IS NOT NULL ORDER BY start_char LIMIT 1""").fetchone()[0]

    def test_exact_offsets_across_pages_and_repeated_words(self):
        child = self.child()
        row = read_block(self.db, "doc", child)
        self.assertEqual(row["content"], "same text same text\nNext page")
        hits = resolve_span(self.db, "doc", child, 10, 24)
        self.assertEqual([h["excerpt"] for h in hits], ["same text", "Next"])
        self.assertEqual([h["page_index"] for h in hits], [0, 1])
        self.assertEqual(hits[0]["rects"], [(.5, .2, 1, .3)])
        self.assertEqual(hits[1]["citation_precision"], "line")
        parent_hits = resolve_span(self.db, "doc", row["parent_block_id"], 10, 24)
        self.assertEqual(hits, parent_hits)
        with self.assertRaises(ValueError):
            resolve_span(self.db, "doc", child, 19, 20)
        with self.assertRaises(LookupError):
            resolve_span(self.db, "another", child)
        self.db.execute("UPDATE indexed_chunks SET content='same text same typo' WHERE id='gen10'")
        with self.assertRaises(ValueError):
            resolve_span(self.db, "doc", child, 0, 9)

    def test_idempotent_replacement_and_removal(self):
        first = self.child()
        install(self.db)
        self.assertEqual(first, self.child())
        self.publish("gen2")
        with self.assertRaises(LookupError):
            read_block(self.db, "doc", first)
        self.assertNotEqual(first, self.child())
        self.db.execute("DELETE FROM document_sections")
        for table in ("reading_blocks", "source_ranges", "hierarchy_versions"):
            self.assertEqual(self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)

    def test_budget_and_overlap_without_lost_characters(self):
        text = ("A small paragraph ends here. 中文内容与跨行文本。🌱\n" * 180) + "end"
        for size, overlap in [(1536, 128), (256, 32)]:
            ranges = list(windows(text, size, overlap))
            self.assertGreater(len(ranges), 1)
            self.assertEqual((ranges[0][0], ranges[-1][1]), (0, len(text)))
            previous = 0
            for a, b in ranges:
                self.assertLessEqual(token_count(text[a:b]), size)
                self.assertLessEqual(token_count(text[a:previous]), overlap)
                self.assertLessEqual(a, previous)
                self.assertGreater(b, previous)
                previous = b


    def test_whole_sentence_overlap_across_parents(self):
        from hierarchy import grouped_blocks
        sentence = "The experiment achieved 89.1% accuracy on the test set."
        text = " ".join([sentence] * 350)
        groups = list(grouped_blocks(text))
        self.assertGreater(len(groups), 1)
        prev = 0
        for start, end, children in groups:
            self.assertLessEqual(token_count(text[start:end]), 1536)
            for a, b in children:
                self.assertTrue(start <= a < b <= end)
                self.assertTrue(text[a:b].strip().startswith("The experiment"))
                self.assertTrue(text[a:b].endswith("set."))
                if prev:
                    self.assertIn(text[a:prev].strip(), (sentence, sentence+" "+sentence))
                    self.assertLessEqual(token_count(text[a:prev]), 32)
                self.assertGreater(b, prev)
                prev = b
        self.assertEqual(prev, len(text))

    def test_abbreviations_decimals_quotes_and_line_wraps(self):
        from hierarchy import sentence_units
        parts = ["See Fig. 3 and Smith et al. for 3.14\npoints.",
                 " E.g. the baseline is 4.2%.", " “有效吗？”", "结果有效。"]
        text = "".join(parts)
        self.assertEqual([text[a:b] for a,b,_ in sentence_units(text, 256)], parts)

    def test_long_fragments_never_overlap(self):
        text = "word " * 620 + "end. " + "next " * 520
        ranges = list(windows(text, 256, 32))
        self.assertGreater(len(ranges), 3)
        self.assertEqual("".join(text[a:b] for a,b in ranges), text)
        for a,b in ranges:
            self.assertLessEqual(token_count(text[a:b]), 256)

    def test_no_partial_overlap_when_sentence_exceeds_budget(self):
        sentence = " ".join(["test"] * 113) + "."
        text = " ".join([sentence] * 5)
        ranges = list(windows(text, 256, 32))
        self.assertEqual(len(ranges), 3)
        self.assertEqual("".join(text[a:b] for a,b in ranges), text)
