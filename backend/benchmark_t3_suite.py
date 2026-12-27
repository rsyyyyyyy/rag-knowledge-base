"""Frozen T3-2B-3B benchmark and T3-2B-3C replay. No model calls without --send.

python benchmark_t3_suite.py --snapshot F:/rag-kb-experiment/tmp/t3-snapshot-cpg7sf0h/data/library.sqlite3
Repeat with --send. Each question uses a fresh evidence pool and SQLite reader.
For a new trial pass --out F:/rag-kb-experiment/tmp/<new-name>. Archived
trials keep their original reference notes, even after citation corrections.
For a paired replay, append --baseline F:/rag-kb-experiment/tmp/t3-2b-3b
--out F:/rag-kb-experiment/tmp/t3-2b-3c --workers 4 before adding --send.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter, time
from types import SimpleNamespace

from benchmark_t3_loop import ROOT, FLASH, OFFICIAL, compact, local, saved_key, snapshot
from hierarchy import read_block
from t3_loop import run_loop, PROMPT
from t3_supplement import EvidencePool

HERE = Path(__file__).resolve().parent
DEFAULT = ROOT/"tmp"/"t3-2b-3b"
REPLAY = ROOT/"tmp"/"t3-2b-3c"
BASELINE_SHA = "da6240b4be24b0839fd3c39a597328a83a63438c03549906cb39114c65d8c71e"
GROUPS = dict(single=10,pair=10,deep=10,absent=5,conflicts=5)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def cases():
    result = []
    for group,count in GROUPS.items():
        rows = load(HERE/"tests"/f"t3_loop_{group}.json")
        if len(rows) != count:
            raise ValueError(group)
        for row in rows:
            ids = row["first"] + row["reserve"]
            if (row["id"] != len(result)+1 or len(row["first"]) != 2 or len(ids)!=5
                    or len(set(ids))!=5 or row["expect"] not in ("answer","absent","conflict")
                    or not row["gold"] or not row["source"]):
                raise ValueError(f'Bad fixture {row["id"]}')
            result.append(row)
    if len({r["question"] for r in result})!=40:
        raise ValueError("Duplicate question")
    return result


def seed_for(db, case, names):
    # Pass only the original user inputs and selected block aliases to the agent.
    hits = []
    doc, gen, version = names[case["paper"]]
    for key in case["first"]+case["reserve"]:
        b = read_block(db,doc,key)
        if b["generation"]!=gen or b["version_id"]!=version or not b["parent_block_id"]:
            raise ValueError("Stale or invalid block")
        objects = [dict(id=oid,kind=kind,number=no,page_index=page) for oid,kind,no,page in db.execute(
            """SELECT DISTINCT v.id,v.kind,v.number,v.page_index FROM visual_objects v
               JOIN block_visual_links l ON v.id=l.object_id WHERE l.block_id=? AND v.generation=?
               ORDER BY v.page_index,v.position,v.id""",(key,gen))]
        hits.append(dict(filename=case["paper"],document_id=doc,child_id=key,objects=objects,
                         rank_signals={},**{k:b[k] for k in ("content","section_title","parent_block_id","page_start")}))
    headings = {doc:db.execute("""SELECT id,title FROM document_sections WHERE doc_id=?
                   AND generation=? AND version_id=? ORDER BY position,id""",(doc,gen,version)).fetchall()}
    batch = SimpleNamespace(first=hits[:2],reserve=hits[2:],candidates=hits,query=case["query"],keywords=[])
    return EvidencePool.from_batch(db,case["question"],batch,headings).seed


def names_for(db):
    result = {}
    for doc,gen,version,raw in db.execute("""SELECT a.doc_id,a.generation,a.version_id,c.metadata
           FROM active_indexes a JOIN catalog_records c
           ON a.doc_id=c.id AND c.kind='documents'"""):
        name = json.loads(raw)["metadata"]["filename"]
        if name in result:
            raise ValueError("Ambiguous file name")
        result[name] = (doc,gen,version)
    return result


def freeze(path, data):
    value = compact(data).encode()
    if not path.exists():
        with path.open("xb") as f:
            f.write(value)
    elif path.read_bytes()!=value:
        raise ValueError(f"Frozen {path.name} changed, select a fresh output directory")
    return sha256(value).hexdigest()


def without_notes(rows):
    return [{k:v for k,v in row.items() if k not in ("source","gold")} for row in rows]


def replay_inputs(baseline, fixtures, snapshot_sha, generated):
    """Check all evidence, navigation, aliases and offsets before any dispatch."""
    raw = (baseline/"manifest.json").read_bytes()
    if sha256(raw).hexdigest() != BASELINE_SHA:
        raise ValueError("Unexpected T3-2B-3B manifest")
    old = json.loads(raw)
    if old["snapshot"] != snapshot_sha or old["model"] != FLASH[0]:
        raise ValueError("Replay snapshot or model changed")

    def verified(name):
        content = (baseline/(name+".json")).read_bytes()
        if sha256(content).hexdigest() != old[name]:
            raise ValueError("Modified baseline " + name)
        return json.loads(content)

    if without_notes(verified("cases")) != without_notes(fixtures):
        raise ValueError("Replay questions, scope or block selection changed")
    records = verified("inputs")["records"]
    # SQLite tuples become lists in JSON. Match their wire representations
    # including key order, then use the archived records, never re-ranked hits.
    if compact(records) != compact(generated):
        changed = sorted(k for k in set(records) | set(generated)
                         if compact(records.get(k)) != compact(generated.get(k)))
        raise ValueError(f"Replay seed or record order changed: {changed}")
    return records


def prepare(path, out, *, baseline=None):
    fixtures = cases()
    # Corrections to reviewer-only annotations cannot affect model requests.
    # Never change a sealed trial, including its original annotations.
    if (out/"manifest.json").exists():
        archived = load(out/"cases.json")
        if archived != fixtures:
            if without_notes(archived) != without_notes(fixtures):
                raise ValueError("Suite changed, select a fresh output directory")
            print("Reference notes updated since this trial. Keeping its frozen cases.json.")
            fixtures = archived
    with closing(snapshot(path)) as db:
        names = names_for(db)
        seeds = {str(c["id"]):seed_for(db,c,names) for c in fixtures}
    snapshot_sha = sha256(path.read_bytes()).hexdigest()
    if baseline is not None:
        seeds = replay_inputs(baseline, fixtures, snapshot_sha, seeds)
    code = {p.name:sha256(p.read_bytes()).hexdigest() for p in HERE.glob("t3_*.py")}
    manifest = dict(snapshot=snapshot_sha, code=code, model=FLASH[0],
                    cases=freeze(out/"cases.json", fixtures),
                    inputs=freeze(out/"inputs.json",dict(prompt=PROMPT, records=seeds)))
    if baseline is not None:
        manifest.update(baseline=BASELINE_SHA, records=sha256(compact(seeds).encode()).hexdigest())
        print("Matched",len(seeds),"archived inputs",manifest["records"],flush=True)
    print("Frozen",len(seeds),"cases",freeze(out/"manifest.json",manifest),flush=True)
    return seeds, manifest


def pending_ids(out, seeds):
    pending = []
    for key,seed in seeds.items():
        i = int(key)
        dest = out/f"q{i:02}.json"
        if not dest.exists():
            if dest.with_suffix(".jsonl").exists():
                raise ValueError(f"Interrupted case {i}: review its log before resending")
            pending.append(i)
            continue
        result = load(dest)
        if (result["id"] != i or result["model"] != FLASH[0] or result["prompt"] != PROMPT
                or result["question"] != seed["payload"]["question"]
                or not result["steps"][-1].get("termination")):
            raise ValueError(f"Cannot resume with mismatched result {i}")
    return pending


def run(path,out,seeds,workers,*,retries=0):
    ids = pending_ids(out,seeds)
    if not ids:
        return
    os.environ.update(HF_HUB_OFFLINE="1",ANONYMIZED_TELEMETRY="False",TOKENIZERS_PARALLELISM="false")
    import chromadb
    from child_search import COLLECTION, ChildIndex
    from english_retrieval import EnglishEmbedding, rerank_children
    from openai import APIError, OpenAI
    key = os.getenv("DEEPSEEK_API_KEY") or saved_key(OFFICIAL)
    if not key:
        raise RuntimeError("Missing DeepSeek configuration")
    vectors = local(path.parent.parent/"chroma")
    uploads = ROOT/"data"/"uploads"
    if not local(vectors/"chroma.sqlite3").is_file() or uploads.resolve()!=uploads.absolute():
        raise ValueError("Bad snapshot or uploads directory")
    setup = perf_counter()
    with TemporaryDirectory(dir=out,ignore_cleanup_errors=True) as scratch:
        copy = shutil.copytree(vectors,Path(scratch)/"chroma")
        with chromadb.PersistentClient(path=str(copy)) as chroma, \
             OpenAI(api_key=key,base_url=OFFICIAL,max_retries=retries,timeout=100) as client:
            coll = chroma.get_collection(COLLECTION,embedding_function=None)
            # Serialise local inference on shared CPU models only. Remote calls may overlap.
            lock = Lock()
            class Embed:
                def embed_query(self, texts):
                    with lock:
                        return list(EnglishEmbedding().embed_query(texts))
            def rerank(query,hits):
                with lock:
                    return list(rerank_children(query,hits))
            index = ChildIndex(SimpleNamespace(connect=lambda:closing(snapshot(path))),coll,Embed(),rerank=rerank)
            ready = perf_counter()
            print("Setup",round(ready-setup,3),"s, pending",len(ids),flush=True)

            def one(i):
                dest = out/f"q{i:02}.json"
                with closing(snapshot(path)) as db, (out/f"q{i:02}.jsonl").open("x",encoding="utf8") as log:
                    def save(step):
                        log.write(compact(step)+"\n")
                        log.flush()
                    start = time()
                    try:
                        result = run_loop(db,seeds[str(i)],index,uploads,client,FLASH[0],on_step=save)
                    except APIError as exc:
                        raise RuntimeError(f"DeepSeek error {getattr(exc,'status_code',None)} at {i}") from None
                    result.update(id=i,start=start,end=time(),model=FLASH[0])
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_text(compact(result),encoding="utf8")
                    tmp.replace(dest)
                    print(i,result["status"],result["steps"][-1]["termination"],result["tool_count"],
                          result["usage"]["total_tokens"],round(result["seconds"],2),flush=True)
            if len(ids)==40:
                one(ids.pop(0))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                pending = [executor.submit(one,i) for i in ids]
                for future in as_completed(pending):
                    future.result()
            print("Wall",round(perf_counter()-ready,3),flush=True)
            del index,coll


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot",type=Path,required=True)
    cli.add_argument("--out",type=Path,default=DEFAULT)
    cli.add_argument("--baseline",type=Path,help="Check and reuse the frozen 3B inputs")
    cli.add_argument("--workers",type=int,choices=range(1,5),default=3)
    cli.add_argument("--send",action="store_true")
    args = cli.parse_args()
    path,out = local(args.snapshot),args.out.resolve()
    if out.parent!=(ROOT/"tmp").resolve() or out in path.parents:
        raise ValueError("Separate experiment directory required")
    baseline = local(args.baseline) if args.baseline else None
    if baseline is not None and (baseline != DEFAULT.resolve() or out != REPLAY.absolute()
                                 or baseline == out):
        raise ValueError("Replay requires the 3B baseline and an isolated 3C output")
    out.mkdir(exist_ok=True)
    seeds,manifest = prepare(path,out,baseline=baseline)
    if args.send:
        # Allow one transient transport/service retry in the replay. Waiting
        # time stays inside the measured call. No retry on a bad model answer.
        run(path,out,seeds,args.workers,retries=1 if baseline is not None else 0)
    if sha256(path.read_bytes()).hexdigest()!=manifest["snapshot"]:
        raise RuntimeError("Snapshot changed")
    print("Unchanged snapshot", manifest["snapshot"])
