import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from catalog import Catalog
from document_reading import direct_material
from hierarchy import install
from ingest_store import IngestStore
from knowledge_search import KnowledgeScope, KnowledgeSearchService
from pdf_evidence import pdf_version
from scoped_reading import (ReadingUnavailable, _sections, _text_pieces, bind_citations,
                            check_reading, read_task, visual_inputs)
from task_entry import Classification
from test_pdf_structure import layout_pdf
from visual_index import VisualIndex
from visual_material import _formula


def task(kind="section", value="3.1", docs=("doc",), folders=()):
    return Classification(type="T2", question="解释 3.1 节", action="explain", status="ready",
                          target=dict(document_ids=list(docs), folder_ids=list(folders)),
                          reading_range=dict(type=kind, value=value))


def row(key, heading, lines):
    text = "\n".join(s for _, s in lines)
    mappings = []
    offset = 0
    for y, line in lines:
        mappings.append(dict(start=offset, end=offset+len(line), rect=[.1, y, .7, y+.01], words=[]))
        offset += len(line)+1
    return (key, text, dict(filename="paper.pdf", page_index=0, section_heading=heading,
                            source_map_json=json.dumps(mappings),
                            text_sha256=hashlib.sha256(text.encode()).hexdigest()))


def hit(kind, label, y, text):
    return dict(kind=kind, label=label, rect=[.05, y, .8, y+.08], page_index=0,
                estimated=True, id=label, number=label[-1], format="layout", position=int(y*100),
                content=text)


class ScopedReadingTest(TestCase):
    def test_composite_heading_aliases_and_exact_priority(self):
        rows = [("a", "6 Discussion and Conclusion", None), ("b", "6.1 Outlook", "a"),
                ("c", "7 Threats to the Conclusion", None), ("d", "References", None)]
        for kind, value in [("conclusion", None), ("section", "第６章"), ("section", "Conclusion"),
                            ("section", "6 Discussion & Conclusion"), ("section", "讨论与结论")]:
            self.assertEqual(_sections(rows, kind, value, "x"), {"a", "b"})
        for title in ["7 Conclusions and Future Work", "第七章 总结与展望", "VI. Concluding Remarks"]:
            self.assertEqual(_sections([("a", title, None)], "conclusion", None, "x"), {"a"})
        self.assertEqual(_sections(rows+[("e", "8 Conclusion", None)], "conclusion", None, "x"), {"e"})
        with self.assertRaises(ReadingUnavailable):
            _sections(rows[2:], "conclusion", None, "x")

    def test_duplicate_number_shows_options_and_never_ignores_explicit_title(self):
        rows = [("a", "3 Background", None), ("b", "3 Method", None),
                ("c", "3.1 Test", "b"), ("d", "3.10 Result", "b")]
        with self.assertRaisesRegex(ReadingUnavailable, "3 Background.*3 Method"):
            _sections(rows, "section", "3", "x")
        for query in ("第 3 章 方法", "3 Method", "方法"):
            self.assertEqual(_sections(rows, "section", query, "x"), {"b","c","d"})
        self.assertEqual(_sections(rows, "section", "第 3.1 节", "x"), {"c"})
        with self.assertRaises(ReadingUnavailable):
            _sections(rows, "section", "4 Method", "x")

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.path = base / "uploads" / "paper.pdf"
        self.path.parent.mkdir()
        layout_pdf(self.path, [(50, 650, 12, "3.1 Test"), (50, 120, 12, "Figure 2. Example")])
        self.version = pdf_version(self.path)
        self.catalog = Catalog(base)
        self.catalog.initialize()
        self.catalog.save("folders", [{"id": "folder", "name": "Test"}])
        self.catalog.save("documents", [{"id": "doc", "metadata": {"filename": "paper.pdf",
                                                                    "folder_id": "folder"}}])
        self.store = IngestStore(self.catalog)
        self.store.initialize()
        self.store.adopt_legacy("doc", self.version, self.path, "g", [
            row("a", "3 Approach", [(.1, "Figure 2. Our method.")]),
            row("b", "3.1 Test", [(.21, "Figure 2 shows an example. (1) s, (2) r."),
                                  (.32, "E = mc"), (.35, "2 (1)"), (.44, "Here c is a constant.")]),
            row("c", "3.2 Other", [(.51, "Another method."), (.62, "Different equation (2)")]),
        ], False)
        with self.catalog.connect() as db, db:
            install(db)
        self.index = VisualIndex(self.catalog)
        self.index.prepare()
        self.service = KnowledgeSearchService(SimpleNamespace(store=self.store, index_lock=RLock()))
        self.hits = [hit("figure", "Figure 2", .08, "An example diagram"),
                     hit("formula", "Eq 1", .31, "E = mc^{2}"),
                     hit("formula", "Eq 2", .61, "OTHER")]

    def build(self):
        with patch("visual_index.scan", return_value=(1, self.hits, [])):
            return self.index.build("doc")

    def read(self, what=None, scope=None):
        return read_task(what or task(), self.service, scope or KnowledgeScope())[1]

    def test_section_removes_only_mapped_lines_once_and_keeps_anchors(self):
        self.build()
        ss = self.read()
        self.assertEqual([s.get("object_label") for s in ss], [None, "公式 1", None, "图 2"])
        self.assertEqual(ss[0]["excerpt"], "Figure 2 shows an example. (1) s, (2) r.")
        self.assertEqual(ss[2]["excerpt"], "Here c is a constant.")
        self.assertEqual(ss[1]["rects"], [self.hits[1]["rect"]])
        self.assertTrue(ss[1]["preview_outline"])
        self.assertEqual(ss[2]["rects"][0][1], .44)
        self.assertEqual(ss[1]["document_version_id"], self.version)
        with self.catalog.connect() as db:
            self.assertEqual(db.execute("""SELECT count(*) FROM block_visual_links
                              WHERE object_id='Eq 1'""").fetchone()[0], 2)
            self.assertIn("2 (1)", db.execute("SELECT content FROM indexed_chunks WHERE id='b'").fetchone()[0])

    def test_parent_page_and_whole_paper_respect_order_and_dedup(self):
        self.build()
        for q in [task("section", "3"), task("page", [1, 1]), task("document", None, (), ("folder",))]:
            ss = self.read(q)
            self.assertEqual([s["object_id"] for s in ss if "object_id" in s], ["Figure 2", "Eq 1", "Eq 2"])
        self.assertEqual(len(self.read(task("section", "Test"))), 4)

    def test_incomplete_or_missing_extraction_keeps_text(self):
        self.assertIn("2 (1)", self.read()[0]["excerpt"])
        self.hits[1].update(format="unavailable", content="")
        self.build()
        self.assertIn("2 (1)", self.read()[0]["excerpt"])

    def test_do_not_widen_a_failed_scope(self):
        self.build()
        for q in (task("page", [1, 3]), task("section", "3.15"), task("abstract", None),
                  task(docs=("doc", "missing")), task(folders=("missing",))):
            with self.assertRaises(ReadingUnavailable):
                self.read(q)
        with self.assertRaises(ReadingUnavailable):
            self.read(scope=KnowledgeScope(document_ids=[]))
        for k, v in (("page", [0, 1]), ("page", [3, 1]), ("page", [False, 2]),
                     ("section", ""), ("conclusion", "4"), ("invalid", None)):
            with self.assertRaises(ValueError):
                task(k, v)

    def test_backfill_idempotence_and_replacement(self):
        self.build()
        self.assertEqual(self.index.pending(), [])
        with patch("visual_index.scan", side_effect=AssertionError):
            self.assertIsNone(self.index.build("doc"))
        self.assertEqual(len(self.index.discover("doc", self.version, 0)["regions"]), 3)
        self.store.adopt_legacy("doc", "other", self.path, "new", [
            row("new", "3.1 Test", [(.3, "Replacement text")])], False)
        self.assertIsNone(self.index.discover("doc", self.version, 0))
        self.assertEqual(self.read()[0]["excerpt"], "Replacement text")
        with self.catalog.connect() as db:
            for table in ("visual_manifests", "visual_objects", "visual_links"):
                self.assertEqual(db.execute("SELECT count(*) FROM "+table).fetchone()[0], 0)

    def test_real_local_scan_and_crop(self):
        count, _, skipped = self.index.build("doc")
        self.assertGreater(count, 0)
        self.assertEqual(skipped, [])
        ss = self.read(task("document", None))
        for n, s in enumerate(ss, 1):
            s["citation_number"] = n
        spec = SimpleNamespace(provider="deepseek", model="deepseek-flash", base_url="https://api.deepseek.com")
        images = visual_inputs(spec, ss, self.store)
        self.assertTrue(images[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        spec.provider = "other"
        self.assertFalse(visual_inputs(spec, ss, self.store))

    def test_citation_ids_are_local_and_only_used_objects_return(self):
        self.build()
        ss = [dict(s, citation_number=n) for n, s in enumerate(self.read(), 1)]
        answer, sources, tokens, report = bind_citations(
            "See [63] [ID:4] [ID:2] [ID:99] [6](#evidence-6) and again [ID:4]", ss)
        self.assertIn("[63]", answer)
        self.assertNotIn("99", answer)
        self.assertNotIn("evidence-6", answer)
        self.assertEqual(answer.count("#evidence-1"), 2)
        self.assertEqual([s["object_id"] for s in sources], ["Figure 2", "Eq 1"])
        self.assertEqual((tokens, report["rejected"]), (0, 1))

    def test_single_line_scripts_and_multiline_fallback(self):
        def char(i, value, y, size):
            return dict(text=value, x0=i*5, top=y, bottom=y+size, upright=True, size=size)
        chars = [char(0, "x", 0, 10), char(1, "i", 5, 7), char(2, "=", 0, 10), char(3, "1", 0, 10)]
        self.assertEqual(_formula(chars), "x_{i}=1")
        self.assertIsNone(_formula(chars+[char(4, "x", 15, 10)]))

    def test_only_words_of_selected_sentence_are_in_the_citation(self):
        prefix = "Table 1.\n"
        text = prefix + "First result. Second result."
        a, b = len(prefix), text.index("Second")
        left, right = [.1, .4, .33, .42], [.34, .4, .63, .42]
        words = [dict(start=a, end=b-1, rect=left, mapped=True),
                 dict(start=b, end=len(text), rect=right, mapped=True)]
        src = dict(id="doc", excerpt=text, source_map=[
            dict(start=a, end=len(text), rect=[.1, .4, .63, .42], words=words)])
        pieces = list(_text_pieces(src, a, len(text), precise=True))
        self.assertEqual([p["excerpt"] for p in pieces], ["First result.", "Second result."])
        self.assertEqual([p["rects"] for p in pieces], [[tuple(left)], [tuple(right)]])
        self.assertEqual(pieces[1]["excerpt_start"], b)
        self.assertEqual(len(list(_text_pieces(src, a, len(text), precise=False))), 1)

    def test_joint_link_preserves_two_exact_offsets_and_never_merges_across_pages(self):
        text = "First point. Second point. Not cited."
        src = dict(id="doc", chunk_id="chunk", page_index=1, excerpt=text, source_map=[
            dict(start=0, end=len(text), rect=[.1, .4, .8, .42], words=[
                dict(start=m, end=n, rect=[x,.4,x+.2,.42], mapped=True)
                for m,n,x in [(0,12,.1), (13,26,.35), (27,37,.6)]])])
        pieces = [dict(s, citation_number=i) for i, s in enumerate(_text_pieces(
            src, 0, len(text), precise=True), 1)]
        answer, used, _, report = bind_citations("概括[ID:1][ID:2]。另一处[ID:1]", pieces)
        self.assertEqual(len(used), 2)
        self.assertEqual(report["merged"], 1)
        self.assertEqual(used[0]["excerpt"], text[:26])
        self.assertEqual(used[0]["rects"], pieces[0]["rects"] + pieces[1]["rects"])
        self.assertNotIn("_separator", used[0])
        self.assertEqual(used[1]["excerpt"], text[:12])
        self.assertIn("[2](#evidence-2)", answer)
        for change in ({"page_index":4}, {"id":"other"}, {"version_id":"v2"}, {"chunk_id":"x"}):
            separate = [pieces[0], dict(pieces[1], **change)]
            self.assertEqual(len(bind_citations("概括[ID:1][ID:2]", separate)[1]), 2)

    def test_translation_requires_ordered_per_unit_references_and_only_one_correction(self):
        q = task("abstract", None)
        q.action = "translate"
        sources = [dict(citation_number=i, id="a", excerpt=str(i)) for i in (1,2)]
        for draft in ["译文", "甲[ID:1]", "甲乙[ID:1][ID:2]", "乙[ID:2]甲[ID:1]", "甲[ID:99]"]:
            retry = Mock(return_value=("甲[ID:1]乙[ID:2]", 81))
            _, used, tokens, report = check_reading(draft, sources, q, direct=True, retry=retry)
            retry.assert_called_once()
            self.assertEqual((len(used), tokens, report["unresolved"]), (2, 81, []))
        failure = Mock(return_value=("译文", 42))
        _, used, tokens, report = check_reading("译文", sources, q, direct=True, retry=failure)
        failure.assert_called_once()
        self.assertFalse(used)
        self.assertTrue(report["unresolved"])
        self.assertEqual(tokens, 42)

    def test_nonstandard_source_labels_do_not_capture_literal_paper_numbers(self):
        ss = [dict(id="doc", citation_number=i, excerpt="文中原有【2】和[1]") for i in (1, 2)]
        retry = Mock()
        text, used, _, _ = check_reading("原有【2】和[1]，`【1】`。结论【1】", ss, task(),
                                         direct=True, retry=retry)
        self.assertEqual(text, "原有【2】和[1]，`【1】`。结论[1](#evidence-1)")
        self.assertEqual(len(used), 1)
        retry.assert_not_called()

    def test_quantity_recheck_is_bounded_to_this_paper_and_authorized_sources(self):
        ss = [dict(id=doc, citation_number=i, excerpt=text) for i,(doc,text) in enumerate([
            ("a","StepAcc is 81.6%."), ("a","We compare 20 models."), ("a","Other."),
            ("b","20 agents.")], 1)]
        retry = Mock(return_value=('{"sources":[[2]]}', 50))
        draft = "比较20个模型，准确率81.6%[ID:1]。"
        answer, used, tokens, report = check_reading(draft, ss, task(), direct=True, retry=retry)
        self.assertEqual(answer, "比较20个模型，准确率81.6%[1](#evidence-1) [2](#evidence-2)。")
        self.assertEqual([s["excerpt"] for s in used], [ss[1]["excerpt"], ss[0]["excerpt"]])
        self.assertEqual(retry.call_args.args[1][0]["choices"], {"2": "We compare 20 models."})
        self.assertFalse(report["unresolved"])
        self.assertEqual(tokens, 50)
        for result in ['{"sources":[[4]]}', '{"sources":[[true]]}', '不合法']:
            retry = Mock(return_value=(result, 21))
            _, used, _, report = check_reading(draft, ss, task(), direct=True, retry=retry)
            self.assertEqual(len(used), 1)
            self.assertTrue(report["unresolved"])
        q = task()
        q.action = "compare"
        retry = Mock(return_value=("A[ID:1] B[ID:4]", 42))
        check_reading("A[ID:1]", ss, q, direct=True, retry=retry)
        retry.assert_called_once()
        retry = Mock()
        check_reading("共1000条[ID:1]", [dict(ss[0], excerpt="1,000 samples")],
                      task(), direct=True, retry=retry)
        retry.assert_not_called()

    def test_compact_direct_input_retains_numbers_and_repeats_header_at_page_or_paper(self):
        ss = [dict(citation_number=i, id=d, filename=d+".pdf", page_index=p, excerpt="evidence")
              for i, (d,p) in enumerate([("a",0),("a",0),("a",1),("b",1)],1)]
        material = direct_material(ss, compact=True)
        self.assertEqual(material.count("a.pdf"), 2)
        self.assertIn("【2 】evidence", material)
        self.assertIn("【4 b.pdf · 页 2】", material)

    def test_subscript_after_punctuation_stays_with_its_own_sentence(self):
        text = "First fact. Memory M .\ni"
        b = text.index("Memory")
        src = dict(id="doc", excerpt=text, source_map=[
            dict(start=0, end=len(text)-2, rect=[.1, .4, .8, .42], words=[
                dict(start=0, end=b-1, rect=[.1, .4, .4, .42], mapped=True),
                dict(start=b, end=len(text)-4, rect=[.41, .4, .7, .42], mapped=True)]),
            dict(start=len(text)-1, end=len(text), rect=[.70, .41, .71, .423], words=[])])
        pieces = list(_text_pieces(src, 0, len(text), precise=True))
        self.assertEqual([p["excerpt"] for p in pieces], ["First fact.", "Memory M .\ni"])

    def test_unique_object_name_resolves_without_search_or_duplicate_links(self):
        self.build()
        ss = [dict(s, citation_number=n) for n, s in enumerate(self.read(), 1)]
        text = "如图2所示，公式（1）对应抽取过程 [ID:2]。图 2 的其他部分未展开。"
        result, used, _, _ = bind_citations(text, ss)
        self.assertEqual([s["object_id"] for s in used], ["Figure 2", "Eq 1"])
        self.assertEqual(result.count("#evidence-"), 2)
        self.assertIn("图2[1](#evidence-1)", result)
        ambiguous = ss + [dict(ss[-1], citation_number=5)]
        self.assertFalse(bind_citations("见图2", ambiguous)[1])
        self.assertFalse(bind_citations("见图2", ss, direct=False)[1])
        self.assertFalse(bind_citations("图20 和 \x60Figure 2\x60", ss)[1])
        self.assertFalse(bind_citations("见图2", ss + [dict(ss[0], id="second", citation_number=5)])[1])
