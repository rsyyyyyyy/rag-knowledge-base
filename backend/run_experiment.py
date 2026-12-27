"""Launch only the isolated library. Run once per terminal with backend or frontend."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

from experiment_storage import BACKEND, ROOT, initialize_empty

PORT = 8003


def environment(root):
    data = root / "data"
    vectors = root / "chroma"
    catalog = data / "library.sqlite3"
    if not (root / "migration.json").is_file() or not vectors.is_dir():
        raise RuntimeError("Missing experiment. Will not fall back to the default database.")
    for path in (root, data, data / "uploads", catalog, vectors, vectors / "chroma.sqlite3"):
        if path.resolve() != path.absolute():
            raise RuntimeError(f"Redirected experiment path: {path}")
    with closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True)) as db:
        for path, in db.execute("""
            SELECT path FROM document_versions UNION ALL
            SELECT json_extract(metadata,'$.metadata.path') FROM catalog_records
            WHERE kind='documents'
        """):
            if path and Path(path).resolve().parent != data / "uploads":
                raise RuntimeError("Document path outside isolated uploads")
    return dict(os.environ, RAG_EXPERIMENT_ROOT=str(root), RAG_DATA_DIR=str(data), RAG_CHROMA_DIR=str(vectors),
                RAG_CHILD_SEARCH="1", RAG_REBUILD_CHROMA="0", RAG_AUTO_METADATA="0",
                VITE_DEV_API_TARGET=f"http://127.0.0.1:{PORT}")


def prepare_hierarchy(root):
    from hierarchy import install
    from child_search import prepare_fts
    env = environment(root)
    path = Path(env["RAG_DATA_DIR"]) / "library.sqlite3"
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        install(db)
        prepare_fts(db)
        return db.execute("""
            SELECT count(DISTINCT generation),count(DISTINCT section_id),
                   sum(parent_block_id IS NULL),sum(parent_block_id IS NOT NULL)
            FROM reading_blocks
        """).fetchone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=["backend", "frontend", "prepare", "visuals"])
    args = parser.parse_args()
    if args.service == "frontend":
        # The frontend only needs the proxy target. It can start before the database.
        return subprocess.call(
            [shutil.which("node") or "node", "node_modules/vite/bin/vite.js",
             "--host", "127.0.0.1", "--port", "5174", "--strictPort"],
            cwd=BACKEND.parent / "frontend",
            env=dict(os.environ, VITE_DEV_API_TARGET=f"http://127.0.0.1:{PORT}"))
    print("Hierarchical library:", ROOT, flush=True)
    if args.service == "backend" and not ROOT.exists():
        initialize_empty(ROOT)
    env = environment(ROOT)
    if args.service == "visuals":
        from catalog import Catalog
        from visual_index import VisualIndex
        index = VisualIndex(Catalog(Path(env["RAG_DATA_DIR"])))
        index.prepare()
        pending = index.pending()
        for i, doc in enumerate(pending, 1):
            print(f"{i}/{len(pending)} {doc}", index.build(doc), flush=True)
        print("Pending:", len(index.pending()))
        return 0
    print("Documents, sections, parents, children:", prepare_hierarchy(ROOT), flush=True)
    if args.service == "prepare":
        return 0
    command = [sys.executable, "run.py", "--local-first", "--port", str(PORT)]
    return subprocess.call(command, cwd=BACKEND, env=env)


if __name__ == "__main__":
    sys.exit(main())
