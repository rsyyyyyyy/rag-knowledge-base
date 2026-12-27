"""Shared storage layout for a new or migrated hierarchical library."""
import json
import os
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
LEGACY = Path("F:/rag-kb-experiment")


def experiment_root():
    configured = os.environ.get("RAG_EXPERIMENT_ROOT", "").strip()
    if configured:
        root = Path(configured).expanduser()
        if not root.is_absolute():
            raise ValueError("RAG_EXPERIMENT_ROOT must be an absolute path")
        return root
    if LEGACY.is_absolute() and (LEGACY / "migration.json").is_file():
        return LEGACY
    return Path.home() / ".nexusmind" / "experiment"


ROOT = experiment_root()


def create_library(root):
    """Create a new catalog exclusively. Existing directories are never adopted."""
    from annotations import AnnotationStore
    from catalog import Catalog
    from chat_history import ChatHistory
    from ingest_store import IngestStore
    from research_notes import ResearchNotes

    if root.resolve() != root.absolute() or root.resolve().is_relative_to((BACKEND / "data").resolve()):
        raise ValueError("The hierarchical library needs an independent directory")
    root.mkdir(parents=True, mode=0o700)
    data = root / "data"
    (data / "uploads").mkdir(parents=True)
    (root / "chroma").mkdir()
    catalog = Catalog(data)
    catalog.initialize()
    store = IngestStore(catalog)
    store.initialize()
    AnnotationStore(catalog).initialize()
    ResearchNotes(catalog).initialize()
    ChatHistory(catalog).initialize()
    return catalog, store


def initialize_empty(root):
    create_library(root)
    # Publish the marker last, exactly as in the migration workflow.
    (root / "migration.json").write_text(
        json.dumps({"mode": "empty", "documents": 0}), encoding="utf8")
