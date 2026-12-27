from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from annotations import AnnotationStore
from catalog import Catalog
from chat_history import ChatHistory
from ingest_store import IngestStore
from migrate_experiment import digest, migrate
from research_notes import ResearchNotes
from run_experiment import environment


class ExperimentTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name).resolve() / "source"
        self.target = self.source.parent / "experiment"
        self.pdf = self.source / "uploads" / "test.pdf"
        self.pdf.parent.mkdir(parents=True)
        self.pdf.write_bytes(b"original file")
        self.catalog = Catalog(self.source)
        self.catalog.initialize()
        AnnotationStore(self.catalog).initialize()
        ResearchNotes(self.catalog).initialize()
        ChatHistory(self.catalog).initialize()
        self.catalog.save("documents", [{"id": "paper", "metadata": {
            "filename": "test.pdf", "path": str(self.pdf), "author": "manual"}}])
        store = IngestStore(self.catalog)
        store.initialize()
        store.adopt_legacy("paper", digest(self.pdf), self.pdf, "old",
                           [("old_chunk", "paper text", {})], False)
        with self.catalog.connect() as db, db:
            db.execute("INSERT INTO chat_threads(id) VALUES ('thread')")
            db.execute("""INSERT INTO chat_turns(thread_id,question,answer,sources,scope,route,rag_enabled)
                           VALUES ('thread','example','reply','[]','{}','general',0)""")

    def test_isolated_migration(self):
        before = digest(self.catalog.path)
        migrate(self.source, self.target)
        with self.assertRaises(FileExistsError):
            migrate(self.source, self.target)
        with patch.dict("os.environ", RAG_DATA_DIR=str(self.source), RAG_CHROMA_DIR="old"):
            env = environment(self.target)
        self.assertEqual(Path(env["RAG_CHROMA_DIR"]), self.target / "chroma")
        catalog = Catalog(Path(env["RAG_DATA_DIR"]))
        with catalog.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM chat_memory_search").fetchone(), (1,))
            self.assertEqual(db.execute("SELECT count(*) FROM indexed_chunks").fetchone(), (0,))
        job = IngestStore(catalog).claim()
        self.assertEqual(job[1], "paper")
        self.assertEqual(job[4]["metadata"]["author"], "manual")
        self.assertEqual(job[4]["metadata"]["path"], job[3])
        Path(job[3]).write_bytes(b"changed")
        self.assertEqual(self.pdf.read_bytes(), b"original file")
        self.assertEqual(before, digest(self.catalog.path))
        with catalog.connect() as db, db:
            db.execute("UPDATE document_versions SET path=?", (str(self.pdf),))
        with self.assertRaises(RuntimeError):
            environment(self.target)

    def test_migrate_before_first_chat_keeps_other_user_data(self):
        with self.catalog.connect() as db, db:
            db.execute("DROP TABLE chat_turns")
            db.execute("DROP TABLE chat_threads")
            db.execute("DROP TABLE chat_memory_search")
            db.execute("DROP TABLE pdf_annotations")
            db.execute("""INSERT INTO research_notes
                          (id,title,body,kind,tags,sources,filenames,updated_at,revision)
                          VALUES ('n','example','retained','manual','[]','[]','','today',1)""")
        before = digest(self.catalog.path)
        report = migrate(self.source, self.target)
        self.assertEqual(before, digest(self.catalog.path))
        self.assertEqual(report["research_notes"], 1)
        for key in ("chat_threads", "chat_turns", "pdf_annotations"):
            self.assertEqual(report[key], 0)
        catalog = Catalog(self.target / "data")
        with catalog.connect() as db:
            self.assertEqual(db.execute("SELECT body FROM research_notes").fetchone(), ("retained",))
        history = ChatHistory(catalog)
        self.assertEqual(history.list(), [])
        self.assertTrue(history.exists(history.create()))

    def test_migration_rejects_incomplete_chat_schema(self):
        with self.catalog.connect() as db, db:
            db.execute("DROP TABLE chat_turns")
        with self.assertRaisesRegex(RuntimeError, "Incomplete chat"):
            migrate(self.source, self.target)
        self.assertFalse(self.target.exists())

    def test_migration_rejects_orphaned_turns(self):
        with self.catalog.connect() as db, db:
            db.execute("PRAGMA foreign_keys = OFF")
            db.execute("UPDATE chat_turns SET thread_id='missing'")
        with self.assertRaisesRegex(RuntimeError, "Invalid destination database"):
            migrate(self.source, self.target)
        self.assertFalse((self.target / "migration.json").exists())

    def test_rejects_wrong_file_and_missing_database(self):
        self.pdf.write_bytes(b"unexpected")
        with self.assertRaises(ValueError):
            migrate(self.source, self.target)
        self.assertFalse(self.target.exists())
        with self.assertRaises(RuntimeError):
            environment(self.target)
