"""Exercise the same storage initialization as the documented entry points."""
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import experiment_storage as storage
import run_experiment as launcher


class HierarchicalStartupTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "new-user" / "library"

    def launch(self, service):
        with patch.object(launcher, "ROOT", self.root), patch(
                "sys.argv", ["run_experiment.py", service]), patch.object(
                launcher.subprocess, "call", return_value=0) as spawn:
            self.assertEqual(launcher.main(), 0)
        return spawn.call_args.kwargs["env"]

    def test_fresh_backend_then_restart_preserves_library(self):
        env = self.launch("backend")
        self.assertEqual(env["RAG_CHILD_SEARCH"], "1")
        self.assertEqual(env["RAG_EXPERIMENT_ROOT"], str(self.root))
        self.assertEqual(env["RAG_CHROMA_DIR"], str(self.root / "chroma"))
        self.assertEqual(env["RAG_DATA_DIR"], str(self.root / "data"))
        self.assertTrue((self.root / "data" / "uploads").is_dir())
        db = sqlite3.connect(self.root / "data" / "library.sqlite3")
        self.addCleanup(db.close)
        for table in ("catalog_records", "reading_blocks", "child_fts", "chat_threads"):
            self.assertEqual(db.execute(f"SELECT count(*) FROM {table}").fetchone(), (0,))
        with db:
            db.execute("INSERT INTO chat_threads(id) VALUES ('preserve-me')")
        self.launch("backend")
        self.assertEqual(db.execute("SELECT id FROM chat_threads").fetchall(), [("preserve-me",)])

    def test_frontend_can_start_first_without_creating_an_empty_migration_target(self):
        env = self.launch("frontend")
        self.assertEqual(env["VITE_DEV_API_TARGET"], "http://127.0.0.1:8003")
        self.assertFalse(self.root.exists())

    def test_never_initialize_an_unrecognized_directory_or_the_standard_library(self):
        self.root.mkdir(parents=True)
        with self.assertRaises(RuntimeError):
            self.launch("backend")
        self.assertFalse(list(self.root.iterdir()))
        with patch.object(storage, "BACKEND", self.base), self.assertRaises(ValueError):
            storage.initialize_empty(self.base / "data")
        self.assertFalse((self.base / "data").exists())

    def test_configured_path_existing_install_and_new_user(self):
        legacy = self.base / "previous"
        with patch.object(storage, "LEGACY", legacy), patch.object(Path, "home", return_value=self.base), \
                patch.dict(os.environ, RAG_EXPERIMENT_ROOT=""):
            self.assertEqual(storage.experiment_root(), self.base / ".nexusmind" / "experiment")
            legacy.mkdir()
            (legacy / "migration.json").write_text("{}", encoding="utf8")
            self.assertEqual(storage.experiment_root(), legacy)
            os.environ["RAG_EXPERIMENT_ROOT"] = str(self.root)
            self.assertEqual(storage.experiment_root(), self.root)
            os.environ["RAG_EXPERIMENT_ROOT"] = "relative"
            with self.assertRaises(ValueError):
                storage.experiment_root()
