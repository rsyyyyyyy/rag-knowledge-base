import json
import sqlite3
import unittest
from contextlib import nullcontext

from fastapi import HTTPException

from graph_bibliography import bibliography


class BibliographyTest(unittest.TestCase):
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

    def paper(self, doc, title, *chunks, **meta):
        data = {"filename": doc+".pdf", "title": title, "path": "private/location", **meta}
        self.db.execute("INSERT INTO catalog_records VALUES (?, 'documents', ?)",
                        (doc, json.dumps({"metadata": data})))
        self.db.execute("INSERT INTO active_indexes VALUES (?, 'current', ?)", (doc, doc))
        for i, item in enumerate(chunks):
            content, version = item if isinstance(item, tuple) else (item, "current")
            self.db.execute("INSERT INTO indexed_chunks VALUES (?,?,?,?)",
                            (f"{doc}-{i}", doc, content, json.dumps({"version_id": version, "page_index": i})))
        self.db.commit()

    def graph(self, *ids):
        try:
            return bibliography(self, list(ids))
        finally:
            self.db.rollback()

    def test_citation_and_cocitation_only_with_selected_witnesses(self):
        self.paper("a", "Urban heat storage under different sky conditions", doi="10.1234/urban")
        self.paper("b", "近地表能量平衡的观测研究", year="2017")
        self.paper("c", "Thermal cartography", "参考文献\n[1] 10.1234/URBAN.",
                   "[2] 李明. 近地表能量平衡的观测研究[J]. 北京大学学报, 2017.")
        self.assertFalse(self.graph("a", "b")["links"])
        report = self.graph("c", "a", "b")
        links = [(e["source"], e["target"], e["kind"]) for e in report["links"]]
        self.assertCountEqual(links, [("c","a","citation"), ("c","b","citation"), ("a","b","cocited")])
        item = next(e for e in report["links"] if e["kind"] == "cocited")["evidence"][0]
        self.assertEqual(item["witness_id"], "c")
        self.assertEqual((item["proof"]["page_index"], item["other_proof"]["page_index"]), (0, 1))
        self.assertNotIn("private/location", json.dumps(report))
        self.assertNotIn("source_map", json.dumps(report))

    def test_shared_references_keep_both_pages_and_deduplicate_work_identifiers(self):
        self.paper("a", "Forest ecology", "Introduction", "References",
                   "[1] Baker. 2024. Flowering dates of alpine plants. doi:10.1234/flower.",
                   "[2] 10.1234/FLOWER.\n[3] arXiv:2203.12345v2.",
                   "[4] Carver. 2023. Sensor networks in evergreen forests.")
        self.paper("b", "Optical satellites", "References\n[1] 10.1234/flower.",
                   "[2] https://doi.org/10.48550/arxiv.2203.12345.",
                   "[3] Carver. 2023. Sensornetworks in evergreen for-\nests. 10.1234/forests.")
        self.paper("c", "Ocean tides", "Introduction\n10.1234/flower is in the main text.")
        result = self.graph("a","b","c")
        self.assertEqual([p["reference_count"] for p in result["papers"]], [3, 3, 0])
        [pair] = result["links"]
        self.assertEqual(pair["kind"], "coupling")
        self.assertCountEqual([e["method"] for e in pair["evidence"]], ["DOI", "arXiv", "完整题名与年份"])
        for e in pair["evidence"]:
            self.assertEqual((e["proof"]["id"], e["other_proof"]["id"]), ("a", "b"))

    def test_conflicting_identifiers_years_short_or_ambiguous_titles_are_not_links(self):
        self.paper("a", "Wetland monitoring", "References",
                   "[1] A. 2018. Nutrient balances in seasonal lakes. 10.1111/one.",
                   "[2] B. 2017. Nutrient balance and seasonal changes.",
                   "[3] C. 2018. Tiny title.",
                   "[4] D. 2017. Stratified lakes in central Europe.")
        self.paper("b", "Wildlife survey", "References",
                   "[1] A. 2018. Nutrient balances in seasonal lakes. 10.1111/two.",
                   "[2] B. 2018. Nutrient balance and seasonal changes.",
                   "[3] C. 2018. Tiny title.")
        self.paper("c", "Stratified lakes in central Europe", doi="10.1111/three")
        self.paper("d", "Stratified lakes in central Europe", doi="10.1111/four")
        self.assertFalse(self.graph("a","b","c","d")["links"])

    def test_doi_takes_priority_over_a_second_title_match(self):
        self.paper("a", "Climatology", "References",
                   "[1] West. 2022. A century of forest fires in California. 10.1234/fire.")
        self.paper("b", "Wildfire history", "References",
                   "[1] 10.1234/fire.", "[2] West. 2022. A century of forest fires in California.")
        [pair] = self.graph("a", "b")["links"]
        self.assertEqual([e["method"] for e in pair["evidence"]], ["DOI"])

    def test_no_edges_from_body_stale_versions_appendices_or_self(self):
        self.paper("a", "River runoff", "First page 10.2222/wind", "References\n[1] 10.2222/water.",
                   ("[2] 10.2222/wind.", "old"), "Appendix A\n10.2222/wind.", doi="10.2222/water")
        self.paper("b", "Wind power", doi="10.2222/wind")
        self.assertEqual(self.graph("b")["links"], [])
        result = self.graph("a", "b")
        self.assertFalse(result["links"])
        self.assertEqual(result["papers"][0]["reference_count"], 0)

    def test_selection_requires_active_unique_papers(self):
        self.paper("a", "Snow cover")
        for ids in ([], ["a", "a"], list("abcdefg"), ["a", "missing"]):
            with self.assertRaises(HTTPException):
                self.graph(*ids)

    def test_trailing_year_citation_and_coupling_have_consistent_evidence(self):
        from graph_bibliography import direct_citations
        from research_discovery import _paper
        self.paper("a", "Measuring coastal erosion using satellites",
                   "References\nAna Costa. Spring tides on barrier islands. Ocean Sci., 2020.",
                   "John Davis. Energy fluxes at tropical shorelines. J. Phys., 2021.")
        self.paper("b", "Spring tides on barrier islands", "References",
                   "John Davis. Energy fluxes at tropical shorelines. J. Phys., 2021.", year=2020)
        self.paper("c", "Spring tides on barrier islands 2.0", year=2020)
        result = self.graph("a", "b", "c")
        self.assertEqual([(e["kind"], e["source"], e["target"]) for e in result["links"]],
                         [("citation", "a", "b"), ("coupling", "a", "b")])
        papers = [_paper(doc, json.loads(metadata)["metadata"]) for doc, metadata in
                  self.db.execute("SELECT id,metadata FROM catalog_records")]
        [direct] = direct_citations(self.db, papers, {k: ("current", k) for k in "abc"}, None, set("abc"))
        self.assertEqual(direct["proof"], result["links"][0]["evidence"][0]["proof"])

    def test_conflicting_author_names_block_title_only_matches(self):
        title = "Microwave spectroscopy and the thermal history of ancient pottery"
        self.paper("a", "An archaeological study", "References\n[1] Miller, J. 2020. " + title + ".")
        self.paper("b", title, authors=["Jane Rivers"], year=2020)
        self.assertEqual(self.graph("a", "b")["links"], [])
