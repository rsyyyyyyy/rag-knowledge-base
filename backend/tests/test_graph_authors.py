import json
import sqlite3
from unittest import TestCase

from graph_entities import extract_entities


class GraphAuthorsTest(TestCase):
    def graph(self, authors, *segments):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE indexed_chunks(id TEXT, generation TEXT, content TEXT, metadata TEXT)")
        for i, segment in enumerate(segments):
            text, page, version = (segment, 0, "v") if isinstance(segment, str) else segment
            db.execute("INSERT INTO indexed_chunks VALUES (?, 'g', ?, ?)",
                       (str(i), text, json.dumps({"page_index": page, "version_id": version})))
        paper = {"id": "test", "filename": "paper.pdf", "authors": authors}
        nodes, links = extract_entities(db, [paper], {"test": ("v", "g")})
        labels = {n["id"]: n["label"] for n in nodes}
        return {labels[e["target"]]: e for e in links if e["kind"] == "authored"}

    def test_multiple_corresponding_authors_with_compressed_byline(self):
        edges = self.graph(["Yifan Wang", "Yunxian Chi", "Zhinan Gou", "Kai Gao"],
                           "YifanWang YunxianChi∗ ZhinanGou∗ KaiGao",
                           "∗YunxianChiandZhinanGouarethecorrespondingauthors.")
        self.assertEqual(edges["Yifan Wang"]["author_roles"], ["first"])
        for person in ["Yunxian Chi", "Zhinan Gou"]:
            self.assertEqual(edges[person]["author_roles"], ["corresponding"])
            self.assertEqual(edges[person]["proof"]["page_index"], 0)
        self.assertEqual(edges["Kai Gao"]["author_roles"], [])

    def test_marker_and_note_are_both_required_and_traceable(self):
        edges = self.graph(["Tongzhen Si", "Penglei Li", "Zihao Dong"],
                           "Tongzhen Sia,c, Penglei Lib,c ,∗, Zihao Donga,c",
                           "* Corresponding author at: School of Engineering.")
        self.assertEqual(edges["Penglei Li"]["label"], "通讯作者")
        self.assertEqual([s["chunk_id"] for s in edges["Penglei Li"]["examples"]], ["1", "0"])
        self.assertFalse(edges["Zihao Dong"]["author_roles"])

    def test_shared_first_and_corresponding_on_one_edge(self):
        edges = self.graph(["Alice Doe", "Bo Yang", "Jo Lee"],
                           "Alice Doe1†*, Bo Yang2†, Jo Lee3",
                           "† These authors contributed equally.\n* Corresponding author.")
        self.assertEqual(edges["Alice Doe"]["author_roles"], ["co_first", "corresponding"])
        self.assertEqual(edges["Bo Yang"]["author_roles"], ["co_first"])
        self.assertEqual(edges["Jo Lee"]["author_roles"], [])

    def test_chinese_roles_and_deduplication(self):
        edges = self.graph(["李明", "张华", "陈伟", "李明"], "李明、张华为共同第一作者。\n通讯作者：陈伟。")
        self.assertEqual([e["author_roles"] for e in edges.values()],
                         [["co_first"], ["co_first"], ["corresponding"]])

    def test_no_promotion_from_unrelated_symbols_later_pages_or_wrong_version(self):
        edges = self.graph(["Kevin Pu", "Ting Zhang", "Kate Jo"],
                           "KevinPu∗ TingZhang KateJo", "∗Projectcompletedduringaninternship.",
                           "Ting Zhang and Kate Jo contributed equally.",
                           ("Corresponding author: Ting Zhang", 1, "v"),
                           ("Corresponding author: Kate Jo", 0, "old"))
        self.assertEqual([e["author_roles"] for e in edges.values()], [["first"], [], []])

    def test_missing_names_or_unattributed_marker(self):
        self.assertEqual(self.graph([], "Corresponding author: Jane Doe"), {})
        edges = self.graph(["Anonymous", "Jane Doe"], "* Corresponding author.")
        self.assertEqual(edges["Jane Doe"]["author_roles"], [])

    def test_adjacent_footnotes_and_metadata_variant(self):
        edges = self.graph(["Jane Roe", "Alex J Park", "Bob Lee", "Zhao Wei"],
                           "JaneRoe1∗ AlexPark1,2∗ BobLee3† ZhaoWei2†",
                           "∗Equal contribution. †Corresponding authors.")
        for name in ["Jane Roe", "Alex Park"]:
            self.assertEqual(edges[name]["author_roles"], ["co_first"])
        self.assertEqual(edges["Alex Park"]["metadata_name"], "Alex J Park")
        for name in ["Bob Lee", "Zhao Wei"]:
            self.assertEqual(edges[name]["author_roles"], ["corresponding"])
            self.assertEqual(len(edges[name]["examples"]), 2)

    def test_ambiguous_abbreviation_does_not_transfer_authorship(self):
        edges = self.graph(["Jane Roe", "Alex J Park", "Alex K Park"],
                           "JaneRoe1 AlexPark2†", "†Corresponding author.")
        self.assertFalse(any('corresponding' in e['author_roles'] for e in edges.values()))

    def test_ignore_reference_section_and_unexplained_last_position(self):
        edges = self.graph(["Jo Lee", "Ming Lin"], "Jo Lee and Ming Lin*\nReferences\nCorresponding author: Ming Lin")
        self.assertEqual(edges["Ming Lin"]["author_roles"], [])
