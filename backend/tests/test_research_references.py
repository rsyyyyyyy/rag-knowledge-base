"""Citation, revision and source-integrity regressions for workbench notes."""
import io
import tempfile
import unittest
from pathlib import Path

from docx import Document
from fastapi import FastAPI
from fastapi.testclient import TestClient

from catalog import Catalog
from research_notes import ResearchNotes, create_notes_router
from research_synthesis import create_synthesis_router


class ReferenceSafety(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.catalog = Catalog(Path(tmp.name))
        self.catalog.initialize()
        # Simulate a library created before note provenance was recorded.
        with self.catalog.connect() as db, db:
            db.execute("""CREATE TABLE research_notes (
                id TEXT PRIMARY KEY, title TEXT, body TEXT, kind TEXT, tags TEXT, sources TEXT,
                filenames TEXT, updated_at TEXT, revision INTEGER)""")
            db.execute("""INSERT INTO research_notes VALUES (
                'old','旧记录','文本 [9](#evidence-9)','writing','[]','[]','','过去',1)""")
        self.notes = ResearchNotes(self.catalog)
        self.notes.initialize()
        self.notes.initialize()
        app = FastAPI()
        app.include_router(create_notes_router(self.notes))
        app.include_router(create_synthesis_router(None, None, None))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.base = "/api/research/notes"
        self.export = "/api/research/export"
        self.data = {
            "title": "降水预测", "kind": "writing", "body": "海温 [1](#evidence-1) 降水 [3](#evidence-3)",
            "generation": "hybrid", "warnings": ["仅为模拟数据，请核对记录。"],
            "sources": [
                dict(id="ocean", version_id="archive", filename="Climate.pdf", citation_number=1, page_index=4),
                dict(id="ocean", document_version_id="current", filename="Climate.pdf", citation_number=3, page_index=1),
                dict(id="land", filename="Unused.pdf", citation_number=2),
            ],
        }

    def test_empty_source_old_notes_migrate_and_legacy_invalid_body_can_be_repaired(self):
        old = self.notes.get("old")
        self.assertEqual(old["generation"], "unknown")
        self.assertIn("9", old["warnings"][0])
        fixed = self.client.put(self.base + "/old", json={**old, "body": "修正文稿", "warnings": []})
        self.assertEqual(fixed.status_code, 200)
        self.assertTrue(fixed.json()["edited"])
        self.assertEqual(self.notes.get("old")["body"], "修正文稿")

    def test_generation_and_warnings_survive_edits_and_both_exports(self):
        created = self.client.post(self.base, json=self.data)
        self.assertEqual(created.status_code, 201, created.text)
        record = created.json()
        self.assertEqual(len(record["sources"]), 2)
        self.assertEqual(record["verification"], "source_linked_review_required")
        url = self.base + "/" + record["id"]
        self.assertEqual(self.client.get(url).json(), record)
        revised = self.client.put(url, json={
            "title": record["title"], "kind": "writing", "revision": 1, "body": "只有降水 [3](#evidence-3)",
            "sources": self.data["sources"]})
        self.assertEqual(revised.status_code, 200)
        latest = self.client.get(url).json()
        self.assertEqual(latest["generation"], "hybrid")
        self.assertTrue(latest["edited"])
        self.assertEqual(latest["warnings"], self.data["warnings"])
        self.assertEqual([s["citation_number"] for s in latest["sources"]], [3])
        for fmt in ["md", "docx"]:
            response = self.client.post(self.export, json={
                **latest, "sources": self.data["sources"], "markdown": latest["body"], "format": fmt})
            self.assertEqual(response.status_code, 200)
            rendered = response.text if fmt == "md" else "\n".join(
                p.text for p in Document(io.BytesIO(response.content)).paragraphs)
            for notice in ["混合来源", "已编辑", "待核实", latest["warnings"][0], "版本 current", "第 2 页"]:
                self.assertIn(notice, rendered)
            for stale in ["Unused.pdf", "版本 archive", "第 5 页"]:
                self.assertNotIn(stale, rendered)

    def test_removed_citations_and_non_workbench_numbers_do_not_create_sources(self):
        for text in [
            r"文献 [2] \[1\] 【3】", "外站 [1](https://example.org/#evidence-1)",
            "~~~\n[3](#evidence-3)\n~~~", r"\[3](#evidence-3)", "\x60[3](#evidence-3)\x60",
        ]:
            result = self.client.post(self.base, json={**self.data, "body": text})
            self.assertEqual(result.status_code, 201, result.text)
            self.assertEqual(result.json()["sources"], [])
            self.assertEqual(result.json()["verification"], "review_required")
            exported = self.client.post(self.export, json={**self.data, "markdown": text, "format": "md"})
            self.assertEqual(exported.status_code, 200)
            self.assertNotIn("原文出处", exported.text)

    def test_notes_and_exports_both_reject_malformed_unbound_or_duplicate_ids(self):
        for bad in ["[9](#evidence-9)", "[1](#evidence-3)", "[2](#evidence-2", "[x](#evidence-1)"]:
            self.assertEqual(self.client.post(self.base, json={**self.data, "body": bad}).status_code, 422)
            self.assertEqual(self.client.post(self.export, json={
                **self.data, "format": "md", "markdown": bad}).status_code, 422)
        for replacements in [
            [dict(id="sea", filename="Ocean.pdf")],
            [self.data["sources"][0]] * 2,
            [dict(self.data["sources"][0], document_version_id="conflicting")],
        ]:
            payload = {**self.data, "sources": replacements, "body": "水温 [1](#evidence-1)"}
            self.assertEqual(self.client.post(self.base, json=payload).status_code, 422)
            self.assertEqual(self.client.post(self.export, json={
                **payload, "markdown": payload["body"], "format": "md"}).status_code, 422)
