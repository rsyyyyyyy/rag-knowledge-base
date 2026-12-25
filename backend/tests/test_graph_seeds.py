import json
import sqlite3
import unittest
from contextlib import nullcontext

from graph_seeds import load_seeds


class SeedTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE catalog_records(id TEXT, kind TEXT, metadata TEXT);
            CREATE TABLE active_indexes(doc_id TEXT, version_id TEXT, generation TEXT);
            CREATE TABLE indexed_chunks(id TEXT, generation TEXT, content TEXT, metadata TEXT);
        """)

    def connect(self):
        return nullcontext(self.db)

    def add(self, key, title, *chunks, **meta):
        data = {"filename": key+".pdf", "title": title, "path": "private/location", **meta}
        self.db.execute("INSERT INTO catalog_records VALUES (?, 'documents', ?)",
                        (key, json.dumps({"metadata": data})))
        if chunks:
            self.db.execute("INSERT INTO active_indexes VALUES (?, 'v2', ?)", (key, key))
        for i, item in enumerate(chunks):
            content, version = item if isinstance(item, tuple) else (item, "v2")
            self.db.execute("INSERT INTO indexed_chunks VALUES (?,?,?,?)",
                            (f"{key}-{i}", key, content,
                             json.dumps({"version_id": version, "page_index": i})))
        self.db.commit()

    def test_selection_order_privacy_and_distinct_research_fields(self):
        self.add("weather", "Bayesian Estimation of Coastal Rainfall",
                 "Abstract\nThis private prose describes our study.", "Keywords: cloud physics; precipitation",
                 "Introduction\nWe compare against CloudCast [12].", tags=["private note"])
        self.add("art", "基于笔触纹理的古代绘画年代鉴定", "摘要\n研究古代山水画。",
                 "关键词：笔触纹理，年代鉴定", filename=r"C:\private\art.pdf")
        self.add("offline", "New Journal of Energy")
        selected, library = load_seeds(self, ["art", "missing", "weather", "art", "offline"])
        self.assertEqual([p["id"] for p in selected], ["art", "weather"])
        self.assertEqual({p["id"] for p in library}, {"weather", "art", "offline"})
        self.assertNotIn("private/location", repr(library))
        self.assertNotIn("abstract", library[0])
        art, weather = selected
        self.assertEqual(art["filename"], "art.pdf")
        self.assertIn("年代鉴定", art["keywords"])
        self.assertIn("Coastal Rainfall", weather["keywords"])
        self.assertIn("cloud physics", weather["keywords"])
        self.assertNotIn("private", repr(weather["keywords"]))
        self.assertIn("private prose", weather["abstract"])
        method = next(f for f in weather["facts"] if f["label"] == "CloudCast")
        self.assertEqual((method["role"], method["reference_numbers"]), ("compares", [12]))
        self.assertEqual(method["proof"]["page_index"], 2)

    def test_explicit_reference_boundaries_numbers_and_source_versions(self):
        self.add("ocean", "Long term salinity changes",
                 "A paragraph mentions 10.1111/not-a-reference.", "References",
                 "[1] A. Garcia. 2020. Ocean circulation in the Arctic. doi:10.7777/journal.\n2020.431.",
                 "[2] B. Ruiz. 2023. Deep currents and Arctic weather. arXiv:2309.\n12345v2.",
                 ("[3] J. Lee. 2019. Correcting a wind prediction. 10.1234/obsolete.", "v1"),
                 "[4] C. Díaz, K. Smith, Scattering and sea surface winds, in: Proceedings of Waves, 2017.",
                 "Appendix A\n10.4321/body")
        [seed], _ = load_seeds(self, ["ocean"])
        refs = seed["references"]
        self.assertEqual([r["number"] for r in refs], [1, 2, 4])
        self.assertEqual(refs[0]["doi"], "10.7777/journal.2020.431")
        self.assertEqual(refs[0]["title"], "Ocean circulation in the Arctic")
        self.assertEqual(refs[0]["proof"]["page_index"], 2)
        self.assertEqual(refs[1]["arxiv"], "2309.12345")
        self.assertEqual(refs[2]["title"], "Scattering and sea surface winds")
        self.assertTrue(all(r["proof"]["version_id"] == "v2" for r in refs))

    def test_chinese_bibliography_and_ambiguous_non_citation(self):
        self.add("art", "古代绘画年代鉴定", "参考文献\n[1] 李明. 古代山水画的纹理分析[J]. 美术研究, 2022.\n"
                 "[2] Unparseable source without a title or publication identity.",
                 "附录\n作者说明\n10.7777/wrong")
        [seed], _ = load_seeds(self, ["art"])
        self.assertEqual([r["title"] for r in seed["references"]], ["古代山水画的纹理分析"])

    def test_year_style_references_do_not_consume_next_author_or_page_number(self):
        self.add("acoustics", "Underwater Sound Propagation",
                 "References\nL. Wang. 2021. Acoustic waves in the Atlantic. 10.1234/ABC-23.\n"
                 "Julia Turner. 2022. Underwater acoustic sensor cali-\nbration. 10.6543/129045.244156.\n12345")
        [seed], _ = load_seeds(self, ["acoustics"])
        refs = seed["references"]
        self.assertEqual([r["doi"] for r in refs], ["10.1234/abc-23", "10.6543/129045.244156"])
        self.assertEqual(refs[1]["title"], "Underwater acoustic sensor calibration")

    def test_absent_metadata_never_turns_body_or_mail_into_lookup_terms(self):
        self.add("sample", "", "contact someone@example.net for personal details.",
                 "Keywords: This sentence has been extracted across unrelated columns, other, or text in-",
                 filename=r"C:\private\sample.pdf")
        [seed], _ = load_seeds(self, ["sample"])
        self.assertEqual(seed["title"], "sample")
        self.assertEqual(seed["references"], [])
        self.assertEqual(seed["keywords"], ["sample"])
