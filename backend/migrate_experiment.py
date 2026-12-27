"""One-time local import of the library into an empty, independent experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from contextlib import closing

from chat_history import ChatHistory
from experiment_storage import BACKEND, ROOT, create_library

SOURCE = BACKEND / "data"
USER_TABLES = ("pdf_annotations", "research_notes", "chat_threads", "chat_turns")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(db):
    # Do not open a live WAL or create SHM files in the source directory.
    for suffix in ("-wal", "-journal"):
        sidecar = Path(str(db) + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise RuntimeError("Source has a pending journal. Retry after writes finish.")
    return digest(db)


def migrate(source, root):
    source = source.resolve(strict=True)
    if root.exists() or root.resolve().is_relative_to(source):
        raise FileExistsError(f"Refusing to merge or overwrite: {root}")
    database = source / "library.sqlite3"
    before = fingerprint(database)
    # A private in-memory snapshot avoids even read-lock side effects on the source.
    with closing(sqlite3.connect(":memory:")) as old:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as original:
            original.backup(old)
        if fingerprint(database) != before or old.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise RuntimeError("Source changed or snapshot invalid")
        versions = {}
        for doc, version, raw in old.execute("SELECT doc_id,version_id,path FROM document_versions"):
            path = Path(raw).resolve(strict=True)
            if path.parent != (source / "uploads").resolve() or digest(path) != version:
                raise ValueError(f"Unexpected PDF location or content for {doc}")
            versions[doc, version] = path
        active = dict(old.execute("SELECT doc_id,version_id FROM active_indexes"))
        records = old.execute("SELECT kind,position,id,metadata FROM catalog_records").fetchall()
        if not active or set(active) != {r[2] for r in records if r[0] == "documents"}:
            raise RuntimeError("Missing active versions, refusing a partial migration")
        # Chat tables are created together on first use. An unused feature has
        # no rows to copy, but a partially missing schema is not an empty chat.
        schema = dict(old.execute("SELECT lower(name), type FROM sqlite_schema WHERE type IN ('table', 'view')"))
        if ("chat_threads" in schema) != ("chat_turns" in schema):
            raise RuntimeError("Incomplete chat schema in source database")
        if any(schema[name] != "table" for name in USER_TABLES if name in schema):
            raise RuntimeError("Unexpected user table type in source database")
        target, store = create_library(root)
        uploads = target.directory / "uploads"
        copies = {}
        for key, path in versions.items():
            dest = uploads / path.name
            if not dest.exists():
                shutil.copyfile(path, dest)
            if dest.samefile(path) or digest(dest) != key[1]:
                raise RuntimeError(f"Copy verification failed for {key[0]}")
            copies[key] = dest

        counts = {}
        with target.connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            for (doc, version), dest in copies.items():
                store.remember_version(db, doc, version, dest)
            for kind, pos, doc, raw in records:
                if kind == "documents":
                    item = json.loads(raw)
                    item["metadata"]["path"] = str(copies[doc, active[doc]])
                    raw = json.dumps(item, ensure_ascii=False)
                    store._enqueue(db, doc, active[doc])
                db.execute("INSERT INTO catalog_records VALUES (?,?,?,?)", (kind, pos, doc, raw))
            for table in USER_TABLES:
                if table not in schema:
                    counts[table] = 0
                    continue
                rows = old.execute(f"SELECT * FROM {table} ORDER BY rowid")
                columns = [c[0] for c in rows.description]
                values = rows.fetchall()
                placeholders = ",".join("?" for _ in columns)
                names = ",".join(columns)
                db.executemany(f"INSERT INTO {table} ({names}) VALUES ({placeholders})", values)
                if db.execute(f"SELECT {names} FROM {table} ORDER BY rowid").fetchall() != values:
                    raise RuntimeError(f"Copy mismatch in {table}")
                counts[table] = len(values)
        ChatHistory(target).initialize()  # Rebuild search terms from copied conversations.
        with target.connect() as db:
            if db.execute("PRAGMA integrity_check").fetchone() != ("ok",) or db.execute("PRAGMA foreign_key_check").fetchall():
                raise RuntimeError("Invalid destination database")
        if before != fingerprint(database):
            raise RuntimeError("Source changed during migration")
        report = dict(source_sha256=before, documents=len(active), folders=len(records)-len(active),
                      verified_versions=len(copies), **counts)
        (root / "migration.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="普通库数据目录，默认 backend/data")
    print("Hierarchical library:", ROOT)
    print(migrate(parser.parse_args().source, ROOT))
