"""Backfill only the isolated experiment while its web worker is stopped."""
from run_experiment import ROOT, environment, PORT
import os
from pathlib import Path
import socket
from threading import RLock
from types import SimpleNamespace


def main():
    os.environ.update(environment(ROOT))
    from catalog import Catalog
    from ingest_store import IngestStore
    from knowledge_search import KnowledgeSearchService
    from experimental_profiles import ExperimentalProfiles
    from model_settings import OFFICIAL, saved_key
    from openai import OpenAI

    with socket.socket() as guard:
        guard.bind(("127.0.0.1", PORT))
        key = os.getenv("DEEPSEEK_API_KEY") or saved_key(OFFICIAL)
        if not key:
            raise RuntimeError("请先配置 DeepSeek")
        catalog = Catalog(Path(os.environ["RAG_DATA_DIR"]))
        store = IngestStore(catalog)
        service = KnowledgeSearchService(SimpleNamespace(store=store, index_lock=RLock()))
        profiles = ExperimentalProfiles(service, lambda: OpenAI(api_key=key, base_url=OFFICIAL,
                                         timeout=300, max_retries=0), "deepseek-flash",
                                        lambda e: str(e) if isinstance(e, ValueError) else type(e).__name__)
        with catalog.connect() as db:
            ids = db.execute("""SELECT doc_id,version_id FROM active_indexes a JOIN catalog_records c
                                ON c.id=a.doc_id AND c.kind='documents'
                                WHERE lower(json_extract(c.metadata,'$.metadata.filename')) LIKE '%.pdf'""").fetchall()
        profiles.store.recover()
        for doc, version in ids:
            profiles.enqueue(doc, version_id=version)
        def work(job):
            profiles.process(job)
            result = profiles.store.get(job["doc_id"], job["config_key"])
            card = result["artifact"] or {}
            print(job["doc_id"][:12], result["state"], result["error"], card.get("token_usage"),
                  card.get("seconds"), len(card.get("notes", [])), flush=True)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = iter(profiles.store.claim, None)
            list(pool.map(work, jobs))


if __name__ == "__main__":
    main()
