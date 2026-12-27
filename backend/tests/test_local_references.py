import json
import sqlite3
import unittest
from contextlib import nullcontext

from local_references import local_references


class LocalReferencesTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE catalog_records(id TEXT, kind TEXT);
            CREATE TABLE active_indexes(doc_id TEXT, version_id TEXT, generation TEXT);
            CREATE TABLE indexed_chunks(generation TEXT, content TEXT, metadata TEXT);
            INSERT INTO catalog_records VALUES ('paper', 'documents');
            INSERT INTO active_indexes VALUES ('paper', 'current', 'active');
        """)

    def connect(self):
        return nullcontext(self.db)

    def add(self, content, page=0, version="current", generation="active"):
        meta = json.dumps({"page_index": page, "version_id": version})
        self.db.execute("INSERT INTO indexed_chunks VALUES (?,?,?)", (generation, content, meta))

    def test_author_year_split_across_chunks_and_pages(self):
        self.add("References", 7)
        self.add("Baevski, A.; Zhou, Y.; and Auli, M. 2020.\nwav2vec 2.0: A Framework", 7)
        self.add("for Learning. In Proceedings, 123–128.\nZhang, H.; Xu, H.;", 7)
        self.add("and Lin, T. 2021a. Multimodal clas-\nsification. In Proceedings.\n"
                 "Zhou, K. 2022b. Learning to prompt. doi:10.1234/ABC.\n"
                 "A Additional Experiments\nUnrelated. 2020. Private paragraph.", 8)
        rows = local_references(self, "paper")
        self.assertEqual([r["title"] for r in rows], [
            "wav2vec 2.0: A Framework for Learning", "Multimodal classification", "Learning to prompt"])
        self.assertEqual([r["page"] for r in rows], [8, 8, 9])
        self.assertTrue(rows[1]["text"].startswith("Zhang, H."))
        self.assertEqual(rows[2]["doi"], "10.1234/abc")
        self.assertNotIn("Unrelated", repr(rows))

    def test_numbered_chinese_ieee_and_unknown_preserve_evidence(self):
        self.add("参考文献\n[1] 李明. 古代山水画的纹理分析[J]. 美术研究, 2022.\n"
                 "[2] A. Doe, “An IEEE title,” Venue, 2021. https://doi.org/10.7777/journal.\n2021.431.\n"
                 "[3] Unknown source\n[4] 10.1234/2023.44.\n附录\n[5] Body text", None)
        rows = local_references(self, "paper")
        self.assertEqual([r["title"] for r in rows], ["古代山水画的纹理分析", "An IEEE title", "", ""])
        self.assertEqual(rows[1]["doi"], "10.7777/journal.2021.431")
        self.assertEqual(rows[2], {"title": "", "text": "[3] Unknown source", "year": None,
                                   "doi": "", "page": None})
        self.assertIsNone(rows[3]["year"])

    def test_ignore_stale_deleted_and_unbounded_body_text(self):
        self.add("Introduction\n[1] Body. 2021. Not a citation. doi:10.1234/other.")
        self.add("References\n[1] Another version", version="old")
        self.add("References\n[1] Another generation", generation="old")
        self.assertEqual(local_references(self, "paper"), [])
        self.assertEqual(local_references(self, "unknown"), [])
        self.add("References\n[1] Active. 2024. Only this title.")
        self.assertEqual(local_references(self, "paper")[0]["title"], "Only this title")
        self.db.execute("DELETE FROM catalog_records")
        self.assertEqual(local_references(self, "paper"), [])

    def test_trailing_year_style_excludes_appendix_and_page_ranges(self):
        self.add("Bibliography\nJohn Smith and Anna Kay. Short survey. Journal, pp. 1935–1944, 2022.\n"
                 "A. White. A second paper. Another Journal, 2020.\n"
                 "A SAMPLE CHOICE FOR VERSION 2.0\nOther. Incorrect title. Venue, 2023.")
        rows = local_references(self, "paper")
        self.assertEqual([(row["title"], row["year"]) for row in rows],
                         [("Short survey", 2022), ("A second paper", 2020)])
