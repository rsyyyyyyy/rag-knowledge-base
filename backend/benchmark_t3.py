"""Offline retrieval benchmark. Run with the experiment venv. No chat API or index sync.

Only the experiment root from run_experiment is accepted. Write the private JSON
report to its tmp folder, never to the repository (it includes original text).
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import unicodedata
from contextlib import closing
from time import perf_counter

from run_experiment import ROOT, environment
from child_search import RERANK_DEPTH

QUESTIONS = Path(__file__).parent / "tests" / "t3_questions.json"


def setup():
    environment(ROOT)
    os.environ.update(HF_HUB_OFFLINE="1", ANONYMIZED_TELEMETRY="False",
                      TOKENIZERS_PARALLELISM="false")


def snapshot(dest):
    for folder, filename in [('data', 'library.sqlite3'), ('chroma', 'chroma.sqlite3')]:
        src = ROOT / folder
        (dest / folder).mkdir(parents=True)
        with closing(sqlite3.connect((src / filename).as_uri()+'?mode=ro', uri=True)) as reader, \
                closing(sqlite3.connect(dest / folder / filename)) as writer:
            reader.backup(writer)
        if folder == 'chroma':
            for item in src.iterdir():
                if item.is_dir():
                    shutil.copytree(item, dest / folder / item.name)


def compact(text):
    return re.sub(r"[^\w.%]|_", "", unicodedata.normalize("NFKC", text).casefold())


def benchmark(dest, depth=RERANK_DEPTH):
    import chromadb
    with chromadb.PersistentClient(path=str(dest / "chroma")) as client:
        return evaluate(dest, client, depth)


def evaluate(dest, client, depth):
    from types import SimpleNamespace
    from threading import RLock
    import numpy as np
    from catalog import Catalog
    from child_search import COLLECTION, ChildIndex
    from english_retrieval import EnglishEmbedding, rerank_children
    from knowledge_search import KnowledgeSearchService, KnowledgeScope
    from task_entry import Classification
    from t3_retrieval import execute_t3, _cosines
    catalog = Catalog(dest / "data")
    collection = client.get_collection(COLLECTION, embedding_function=None)
    index = ChildIndex(catalog, collection, EnglishEmbedding(), rerank=rerank_children)
    service = KnowledgeSearchService(SimpleNamespace(store=SimpleNamespace(catalog=catalog),
                                                     child_index=index, index_lock=RLock()))
    scope = KnowledgeScope()
    docs = service._documents(scope)
    names = {d["filename"]: k for k, d in docs.items()}
    if len(names) != len(docs):
        raise ValueError("Ambiguous filenames in experiment")
    with catalog.connect() as db:
        chunks = {k: dict(paper=docs[d]["filename"], section=s, page=p+1, end=q+1, content=text,
                          parent=parent, tokens=tokens) for k, d, s, p, q, text, parent, tokens in db.execute("""
                SELECT b.id,s.doc_id,s.title,b.page_start,b.page_end,b.content,b.parent_block_id,b.token_count
                FROM reading_blocks b JOIN document_sections s ON s.id=b.section_id
                JOIN active_indexes a ON a.doc_id=s.doc_id AND b.generation=a.generation
                WHERE b.parent_block_id IS NOT NULL""")}
    body = {k: compact(v["content"]) for k, v in chunks.items()}
    tests = json.loads(QUESTIONS.read_text("utf8"))
    results, extras, used = [], [], set()

    def query(case, key):
        return dict(document_id=key, query=case["query"], keywords=case["keywords"], section=case.get("section"))

    def run(question, ids, queries, separate=False, diverse=False):
        task = Classification(type="T3", status="ready", question=question, coverage=(
            "per_document" if separate else "global"), target=dict(document_ids=ids, folder_ids=[]),
            queries=queries, diversify_documents=diverse)
        start = perf_counter()
        ret = execute_t3(task, service, scope, use_mmr=True, depth=depth)
        elapsed = round((perf_counter() - start)*1000, 1)
        groups = []
        for b in ret.batches:
            stats = b.stats
            ids = [h["child_id"] for h in b.candidates]
            order = [h["child_id"] for h in b.first + b.reserve]
            if len(ids) > 1 and not (stats["reranked"] and stats["mmr"]):
                raise RuntimeError("reranking or MMR unavailable")
            stages = dict(**stats["lanes"], rrf=stats["rrf"], pool=sorted(ids, key=stats["rrf"].index),
                          rerank=ids, mmr=order)
            used.update(stats["rrf"])
            if set(ids) != set(order) or len(ids) != len(set(ids)):
                raise AssertionError("Candidate identities changed")
            scores = {h["child_id"]: [h.get("rerank_score"), h.get("mmr_score")] for h in b.candidates}
            sim = _cosines(collection, b.candidates) if ids else None

            def similarity(order):
                head = [ids.index(k) for k in order[:4]]
                return float(np.mean([sim[i, j] for i in head for j in head if i < j])) if len(head)>1 else None

            groups.append(dict(stages=stages, scores=scores, limit=len(b.first), query=b.query,
                               keywords=b.keywords, ms=[stats[k] for k in ("recall_ms","rerank_ms","mmr_ms")],
                               similarity=[similarity(ids), similarity(order)]))
        return dict(question=question, elapsed=elapsed, groups=groups, excerpts=len(ret.sources),
                    mapped=sum(bool(s.get("rects")) for s in ret.sources))

    for i, case in enumerate(tests, 1):
        name = case["paper"]
        key = None if case.get("global_search") else names[name]
        anchors = [compact(a) for a in case["anchors"]]
        gold = [k for k, chunk in chunks.items() if chunk["paper"] == name
                and (not case.get("section") or chunk["section"].split()[0] == case["section"].split()[0]
                     or chunk["section"].startswith(case["section"].split()[0]+"."))
                and all(a in body[k] for a in anchors)]
        if not gold:
            raise ValueError(f"Check reference for {i} in {name}")
        used.update(gold)
        result = run(case["question"], [key] if key else [], [query(case, key)])
        results.append({**case, **result, "gold": gold})
        if i % 10 == 0:
            print(f"{i}/{len(tests)}", flush=True)

    compare = [tests[14], tests[16]]
    keys = [names[c["paper"]] for c in compare]
    extras.append(run("比较 AgentAuditor 的 ASSEBench 和 AgentProcessBench 的数据规模。",
                      keys, [query(c, k) for c, k in zip(compare, keys)], separate=True))
    for q, english, words, separate in [
        ("库中哪些论文研究了智能体过程评估？", "Which studies evaluate the process quality of agent trajectories?",
         ["process evaluation", "agent trajectories", "step-level"], False),
        ("逐篇查找实验中使用的基准和数据集。", "Which datasets and benchmarks are used in the experiments?",
         ["benchmark", "dataset", "experiments"], True)]:
        extras.append(run(q, [], [dict(document_id=None, query=english, keywords=words)],
                          separate=separate, diverse=not separate))
    return dict(tests=results, extras=extras, count=len(chunks), documents=len(names), depth=depth,
                chunks={k: chunks[k] for k in sorted(used)})


def metrics(report):
    tests = report["tests"]
    for lane in tests[0]["groups"][0]["stages"]:
        ranks = [next((i for i, k in enumerate(t["groups"][0]["stages"][lane][:16], 1)
                       if k in t["gold"]), 0) for t in tests]
        print(lane, "hit@1/4/16", *[sum(0 < r <= n for r in ranks) for n in (1, 4, 16)],
              "MRR@16", round(sum(1/r for r in ranks if r) / len(tests), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=RERANK_DEPTH, help="Number of candidates to rerank")
    args = parser.parse_args()
    setup()
    (ROOT/"tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="t3-snapshot-", dir=ROOT/"tmp",
                                      ignore_cleanup_errors=True) as directory:
        dest = Path(directory)
        snapshot(dest)
        data = benchmark(dest, args.depth)
    metrics(data)
    output = dest.with_suffix(".json")
    output.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    print(output)
