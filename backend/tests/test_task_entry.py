import json
import tempfile
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from catalog import Catalog
from ingest_store import IngestStore
from knowledge_search import KnowledgeScope, KnowledgeSearchService
from task_entry import Classification, classify, render_catalog


class EntryTest(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "test.pdf"
        path.write_bytes(b"pdf")
        catalog = Catalog(path.parent)
        catalog.initialize()
        catalog.save("folders", [{"id": "default", "name": "默认文件夹"},
                                 {"id": "other", "name": "Other"}])
        catalog.save("documents", [
            {"id": "a", "metadata": {"filename": "a.pdf", "year": 2025,
                                     "uploaded_at": "2025", "authors": ["Alice"]}},
            {"id": "b", "metadata": {"filename": "b.pdf", "folder_id": "other"}}])
        store = IngestStore(catalog)
        store.initialize()
        store.adopt_legacy("a", "v1", path, "g1", [
            ("c1", "Example text.", dict(page_index=3, section_heading="3 Example",
                                         filename="a.pdf", chunk_index=0, version_id="v1"))], False)
        self.service = KnowledgeSearchService(SimpleNamespace(store=store, index_lock=RLock()))
        self.profiles = SimpleNamespace(store=Mock(), config_key="test")
        self.profiles.store.get.return_value = {"state": "not_generated", "artifact": None}
        self.state = {}

    def ask(self, fields, docs=(), folders=(), scope=None, **filters):
        task = Classification(type="T1", status="ready", question="test", fields=fields,
                              filters=filters, target=dict(document_ids=list(docs), folder_ids=list(folders)))
        return render_catalog(task, self.service, self.profiles, scope or KnowledgeScope(), self.state)

    def test_reject_unsupported_parameters(self):
        with self.assertRaises(ValueError):
            self.ask(["full_text"])
        with self.assertRaises(ValueError):
            self.ask(["document_list"], year="2025")
        with self.assertRaises(ValueError):
            Classification(type="T0", status="ready", question="test", fields=["authors"])

    def test_default_folder_and_missing_year(self):
        self.assertIn("**1 篇**", self.ask(["document_count"], folders=["default"]))
        answer = self.ask(["document_list"], year=2025)
        self.assertIn("年份缺失 1 篇", answer)
        self.assertNotIn("b.pdf", answer)
        self.assertIn("未记录", self.ask(["year"], ["b"]))

    def test_scope_and_stale_id(self):
        self.ask(["authors"], ["a"])
        for doc in ["b", "gone"]:
            answer = self.ask(["authors"], [doc], scope=KnowledgeScope(document_ids=["a"]))
            self.assertIn("重新指定", answer)
            self.assertNotIn(".pdf", answer)
        self.assertIn("**0 篇**", self.ask(["document_count"], scope=KnowledgeScope(document_ids=[])))
        self.assertEqual(self.state["focus"][0]["id"], "a")

    def test_card_and_sections(self):
        self.assertIn("#library/a/v1/3", self.ask(["sections"], ["a"]))
        self.assertIn("#library/a/v1/profile", self.ask(["paper_card"], ["a"]))
        self.profiles.store.get.return_value = {"artifact": {
            "fields": {"methodology": ["m"]},
            "notes": [{"id": "m", "text": "Example", "evidence": [{"page_index": 3}]}]}}
        answer = self.ask(["paper_card"], ["a"])
        self.assertIn("Example", answer)
        self.assertIn("[第 4 页](#library/a/v1/3)", answer)

    def test_t3_plan_can_be_repaired_once_without_widening_scope(self):
        client = Mock()
        call = client.chat.completions.create
        snapshot = dict(available_documents=[], working_state={}, folders=[], catalog_truncated=False)

        def plan(doc, count):
            query = dict(document_id=doc, query="cost and accuracy", keywords=["cost", "accuracy"])
            payload = dict(type="T3", status="ready", question="cost and accuracy", coverage="global",
                           target=dict(document_ids=[doc], folder_ids=[]), queries=[query] * count)
            msg = SimpleNamespace(content=json.dumps(payload))
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=SimpleNamespace(total_tokens=11))

        call.side_effect = [plan("a", 2), plan("a", 1)]
        task, tokens = classify(client, "test", "question", [], snapshot)
        self.assertEqual(tokens, 22)
        self.assertEqual(task.target.document_ids, ["a"])
        for second in [plan("b", 1), plan("a", 2)]:
            call.reset_mock()
            call.side_effect = [plan("a", 2), second]
            with self.assertRaises(ValueError):
                classify(client, "test", "question", [], snapshot)
            self.assertEqual(call.call_count, 2)

    def test_general_classification_keeps_focus_and_group(self):
        self.ask(["document_list"])
        self.assertIn("Alice", self.ask(["authors"], ["a"]))
        client = Mock()
        payload = dict(type="T0", status="ready", question="What is RAG?")
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))], usage=None)
        task, _ = classify(client, "test", "What is RAG?", [], dict(
            available_documents=[], working_state=self.state, folders=[], catalog_truncated=False))
        self.assertEqual(task.type, "T0")
        sent = json.loads(client.chat.completions.create.call_args.kwargs["messages"][-1]["content"])
        self.assertEqual(sent["working_state"], {"focus": ["a"], "group": ["a", "b"]})
        self.assertEqual(self.state["focus"][0]["id"], "a")
