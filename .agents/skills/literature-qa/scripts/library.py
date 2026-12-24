"""Local, read-only inspection of the isolated literature experiment."""
import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def inspect(db, action, doc=None, item=None, offset=0):
    def rows(sql, *params):
        return [dict(row) for row in db.execute(sql, params)]

    if action == "catalog":
        folders = [json.loads(row[0]) for row in db.execute(
            "SELECT metadata FROM catalog_records WHERE kind='folders' ORDER BY position")]
        default = next((f["id"] for f in folders if not f.get("parent_id")
                        and f.get("name") == "默认文件夹"), None)
        docs = rows("""
            SELECT c.id, json_extract(c.metadata,'$.metadata.filename') AS filename,
                   coalesce(nullif(json_extract(c.metadata,'$.metadata.folder_id'),''), ?) AS folder_id,
                   a.version_id IS NOT NULL AS searchable
            FROM catalog_records c LEFT JOIN active_indexes a ON a.doc_id=c.id
            WHERE c.kind='documents' ORDER BY c.position""", default)
        return dict(total=len(docs), searchable=sum(d["searchable"] for d in docs),
                    folders=[{k: f.get(k) for k in ("id", "name", "parent_id")} for f in folders],
                    documents=docs)

    record = db.execute("""SELECT metadata FROM catalog_records
        WHERE kind='documents' AND id=?""", (doc,)).fetchone()
    if not record:
        raise LookupError("Document not in experiment catalog")
    if action == "metadata":
        meta = json.loads(record[0])["metadata"]
        return {k: meta.get(k) for k in ("title", "filename", "authors", "author", "year",
                                        "venue", "doi", "abstract", "tags", "folder_id")}
    active = db.execute("SELECT version_id,generation FROM active_indexes WHERE doc_id=?", (doc,)).fetchone()
    if not active:
        return {"state": "not_ready"}
    version, generation = active
    key = (doc, version, generation)
    if action == "profile":
        cards = rows("""SELECT config_key,updated_at,content FROM document_profiles
            WHERE doc_id=? AND version_id=? AND generation=? ORDER BY updated_at DESC""", *key)
        for card in cards:
            card["content"] = json.loads(card["content"])
        return dict(state="stored" if cards else "no_stored_card", cards=cards)
    if action == "sections":
        return rows("""SELECT id,parent_id,title,level,page_start,page_end FROM document_sections
            WHERE doc_id=? AND version_id=? AND generation=? ORDER BY position""", *key)
    if action == "block":
        from hierarchy import read_block
        return read_block(db, doc, item)
    fields = "c.id AS chunk_id,c.content,json_extract(c.metadata,'$.page_index') AS page_index"
    if action == "passage":
        data = rows(f"""SELECT {fields} FROM indexed_chunks c
            WHERE c.doc_id=? AND c.generation=? AND c.id=?""", doc, generation, item)
        if not data:
            raise LookupError("Passage not found in this document version")
        return data[0]
    if action != "section":
        raise ValueError("Unknown action")
    if not rows("""SELECT id FROM document_sections WHERE doc_id=? AND version_id=?
                AND generation=? AND id=?""", *key, item):
        raise LookupError("Section not found in this document version")
    data = rows(f"""SELECT {fields} FROM section_passages p
        JOIN indexed_chunks c ON c.id=p.chunk_id AND p.generation=c.generation
        WHERE c.doc_id=? AND c.generation=? AND p.section_id=?
        ORDER BY p.position LIMIT 7 OFFSET ?""", doc, generation, item, offset)
    return dict(passages=data[:6], next_offset=offset+6 if len(data)>6 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("catalog", "metadata", "profile", "sections", "section", "passage", "block"):
        command = sub.add_parser(name)
        if name != "catalog":
            command.add_argument("doc")
        if name in ("section", "passage", "block"):
            command.add_argument("item")
        if name == "section":
            command.add_argument("--offset", type=int, default=0)
    args = vars(parser.parse_args())
    if args.get("offset", 0) < 0:
        parser.error("offset must be nonnegative")
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "backend"))
    from run_experiment import ROOT, environment
    environment(ROOT)
    uri = (ROOT / "data/library.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        result = inspect(db, **args)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (LookupError, ValueError, sqlite3.Error, OSError) as exc:
        sys.exit(str(exc))
