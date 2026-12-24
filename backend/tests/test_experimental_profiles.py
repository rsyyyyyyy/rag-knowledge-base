"""Integration tests use only temporary SQLite and locally generated PDF data."""
import json
import tempfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from reportlab.pdfgen.canvas import Canvas

from catalog import Catalog
from experimental_profiles import ExperimentalProfiles, FIELDS, CHAPTER, validated
from ingest_store import IngestStore
from ingestion import Ingestion
from knowledge_search import KnowledgeSearchService
from pdf_evidence import pdf_version


class SmartReadingTests(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.catalog = Catalog(root)
        self.catalog.initialize()
        self.store = IngestStore(self.catalog)
        self.store.initialize()
        self.ingest = Ingestion(self.store, Mock(), lambda texts: [[0.0] for _ in texts], Mock(), Mock())
        self.search = KnowledgeSearchService(self.ingest)
        self.client = Mock()
        self.client.chat.completions.create.side_effect = self.respond
        self.cards = ExperimentalProfiles(self.search, lambda: nullcontext(self.client), "test", str)
        self.cards.initialize_chapters()
        self.ingest.on_publish = self.cards.enqueue
        self.path = root / "paper.pdf"

    def respond(self, **kwargs):
        import re
        system, material = [m["content"] for m in kwargs["messages"]]
        first = re.search(r"\[(S\d+\.\d+)\] The study", material)[1]
        data = {key: [{"text": "实验研究问题", "refs": [first]}]
                for key in (CHAPTER if "只总结给出的章节" in system else FIELDS)}
        if "keywords" in data:
            data["keywords"][0]["text"] = "实验（experiment）、研究（study）、阅读（reading）、测试（test）"
        return SimpleNamespace(usage=SimpleNamespace(total_tokens=10, prompt_tokens=6),
                               choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=json.dumps(data)))])

    def upload(self, extra=""):
        pdf = Canvas(str(self.path))
        pdf.drawString(48, 690, "The study examines an experiment about reading. Test data." + extra)
        pdf.save()
        self.version = pdf_version(self.path)
        job = self.store.enqueue({"id": "a", "metadata": {"filename": self.path.name}},
                                 self.version, self.path, new=not extra)
        self.ingest._process(*self.store.claim())
        return job

    def test_publish_triggers_card_and_chapter_is_opt_in(self):
        generation = self.upload()
        job = self.cards.store.claim()
        self.assertEqual(job["generation"], generation)
        self.cards.process(job)
        result = self.cards.enqueue("a")
        self.assertEqual(result["state"], "ready", result["error"])
        self.assertIsNone(self.cards.store.claim())
        card = result["artifact"]
        self.assertEqual(set(card["fields"]), {"summary", "keywords", "research_problem",
                                              "contributions", "methodology", "experiments", "limitations"})
        self.assertTrue(all(card["fields"].values()))
        self.assertEqual(card["model_calls"], 1)
        source = card["notes"][0]["evidence"][0]
        self.assertEqual(source["page_index"], 0)
        self.assertTrue(source["rects"])
        args = ("a", self.version, generation, source["section_id"])
        self.assertIsNone(self.cards.chapter(*args))
        chapter = self.cards.chapter(*args, create=True)
        self.assertEqual(chapter["notes"][0]["text"], "实验研究问题")
        self.assertEqual(self.cards.chapter(*args)["created_at"], chapter["created_at"])
        self.assertEqual(self.client.chat.completions.create.call_count, 2)
        self.upload(" Updated.")
        with self.assertRaises(ValueError):
            self.cards.chapter(*args)
        self.assertIsNone(self.cards.store.get("a", self.cards.config_key)["artifact"])

    def test_version_replaced_during_generation(self):
        self.upload()
        old = self.cards.store.claim()
        self.upload(" Changed.")
        self.cards.process(old)
        self.assertFalse(self.client.chat.completions.create.called)
        self.assertIsNone(self.cards.store.get("a", self.cards.config_key)["artifact"])

    def test_bad_reference_number_percent_and_hash(self):
        text = "The score reached 42 in the task."
        src = dict(id="a", section_id="s", chunk_id="c", excerpt=text)
        lookup = {"S01.1": (dict(id="s", title="Test"), src, 0, len(text))}
        items = [dict(text=t, refs=[k]) for t, k in [
            ("得分42", "S01.1"), ("得分42%", "S01.1"), ("得分43", "S01.1"), ("得分42", "S02.1")]]
        notes, rejected = validated({"experiments": items[:3]}, lookup, ["experiments"])
        self.assertEqual([n["text"] for n in notes], ["得分42"])
        self.assertEqual(len(rejected), 2)
        self.assertFalse(validated({"summary": [items[-1]]}, lookup, ["summary"])[0])
        src["text_sha256"] = "stale"
        self.assertFalse(validated({"summary": [items[0]]}, lookup, ["summary"])[0])
