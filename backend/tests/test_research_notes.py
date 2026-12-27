import tempfile
from pathlib import Path
from unittest import TestCase

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from catalog import Catalog
from research_notes import NoteDraft, NoteEdit, ResearchNotes, create_notes_router


class NotesTest(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.catalog = Catalog(Path(tmp.name))
        self.catalog.initialize()
        self.notes = ResearchNotes(self.catalog)
        self.notes.initialize()

    def test_note_roundtrip_search_and_snapshot(self):
        ref = dict(id="d", filename="Paper A.pdf", version_id="v1", page_index=4,
                   excerpt="source text", rects=[[0.1, 0.1, 0.6, 0.3]], citation_number=1)
        saved = self.notes.save(NoteDraft(title="论点", body="方法 [1](#evidence-1)",
                                          tags=[" x", "x", "课题"], kind="review", sources=[ref]))
        second = ResearchNotes(self.catalog)
        second.initialize()
        self.assertEqual(second.get(saved["id"]), saved)
        self.assertEqual(saved["tags"], ["x", "课题"])
        self.assertEqual(saved["sources"], [ref])
        for term in ["论点", "方法", "paper A", "课题"]:
            self.assertEqual(second.list(term, "review", 0, 10)["total"], 1)
        self.assertFalse(second.list("%", "", 0, 10)["notes"])
        self.assertFalse(second.list("", "manual", 0, 10)["notes"])

    def test_answer_note_keeps_visual_outlines_and_text_citations_on_edit(self):
        base = dict(id="d", filename="paper.pdf", version_id="v1", document_version_id="v1")
        table = dict(base, citation_number=1, page_index=5, excerpt="表 1", rects=[[0.1, 0.2, 0.9, 0.4]],
                     object_id="obj-1", object_kind="table", object_label="表 1",
                     object_format="markdown", citation_precision="fragment", preview_outline=True)
        text = dict(base, citation_number=2, page_index=10, excerpt="正文", rects=[[0.1, 0.1, 0.4, 0.2]],
                    page_check="review_layout", citation_precision="quote")
        refs = [table, text]
        saved = self.notes.save(NoteDraft(title="成本", kind="answer", sources=refs,
                                          body="生成成本 [1](#evidence-1)，评估费用 [2](#evidence-2)"))
        reopened = self.notes.get(saved["id"])
        self.assertEqual(reopened["sources"], refs)
        edit = NoteEdit(**{**reopened, "title": "费用对比"})
        self.notes.save(edit, saved["id"])
        self.assertEqual(self.notes.get(saved["id"])["sources"], refs)

    def test_update_and_delete_check_revision(self):
        saved = self.notes.save(NoteDraft(title="a", body="b"))
        key = saved["id"]
        edit = NoteEdit(**{**saved, "body": "new"})
        self.assertEqual(self.notes.save(edit, key)["revision"], 2)
        with self.assertRaises(HTTPException) as conflict:
            self.notes.save(edit, key)
        self.assertEqual(conflict.exception.status_code, 409)
        with self.assertRaises(HTTPException):
            self.notes.delete(key, 1)
        self.assertEqual(self.notes.get(key)["body"], "new")
        self.notes.delete(key, 2)
        with self.assertRaises(HTTPException) as gone:
            self.notes.get(key)
        self.assertEqual(gone.exception.status_code, 404)

    def test_reject_unsafe_or_ambiguous_evidence(self):
        src = dict(id="a", filename="a.pdf", citation_number=1)
        for refs in [[src, src], [dict(src, rects=[[1, 0, 0, 1]])], [dict(src, sourceUrl="javascript:alert(0)")],
                     [dict(src, object_kind="unknown")], [dict(src, object_label="a" * 513)],
                     [dict(src, page_check="verified")]]:
            with self.assertRaises(ValidationError):
                NoteDraft(title="t", body="b", sources=refs)
        with self.assertRaises(ValidationError):
            NoteDraft(title="  ", body="b")

    def test_http_roundtrip_with_mixed_chat_sources(self):
        api = FastAPI()
        api.include_router(create_notes_router(self.notes))
        base = "/api/research/notes"
        payload = {
            "title": "实验条件", "kind": "answer", "body": "中文笔记 [1](#evidence-1)",
            "sources": [
                {"id": "doc", "version_id": "original", "filename": "paper.pdf", "page_index": 2,
                 "citation_number": 1, "excerpt": "evidence", "rects": [[0.1, 0.2, 0.7, 0.3]]},
                {"id": "attachment", "filename": "online", "attachmentBasis": "abstract",
                 "sourceUrl": "https://example.org/article", "excerpt": "test abstract"},
            ],
        }
        with TestClient(api) as client:
            created = client.post(base, json=payload)
            self.assertEqual(created.status_code, 201, created.text)
            path = base + "/" + created.json()["id"]
            self.assertEqual(client.get(path).json()["sources"], payload["sources"])
            listed = client.get(base, params={"q": "实验", "kind": "answer"}).json()
            self.assertEqual(listed["total"], 1)
            self.assertNotIn("sources", listed["notes"][0])
            updated = client.put(path, json={**payload, "tags": ["综述"], "revision": 1})
            self.assertEqual(updated.json()["revision"], 2)
            self.assertEqual(client.delete(path, params={"revision": 1}).status_code, 409)
            self.assertEqual(client.delete(path, params={"revision": 2}).status_code, 204)
            self.assertEqual(client.get(path).status_code, 404)
