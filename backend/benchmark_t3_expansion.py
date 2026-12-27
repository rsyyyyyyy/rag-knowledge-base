"""Paired re-search and visual reading replay on experiment snapshots only."""
import argparse
from contextlib import closing
from hashlib import sha256
import os
from pathlib import Path
import shutil
from time import perf_counter
from types import SimpleNamespace

from benchmark_t3_supplement import FLASH, ROOT, local, read, run_jobs, snapshot, wire
import t3_assessment_v4 as v4
import t3_expansion as tools
from t3_supplement import EvidencePool, PROMPT


def freeze(path, data):
    encoded = data if isinstance(data, bytes) else wire(data).encode()
    if path.is_file():
        if path.read_bytes() != encoded:
            raise ValueError(f"Different inputs for {path.name}. Use a new output folder.")
    else:
        with path.open("xb") as f:
            f.write(encoded)


def baseline_cases(baseline, ids):
    frozen = read(baseline/"tools-v4"/"inputs.json")
    previous = read(baseline/"comparison.json")["tools"]["rows"]
    if frozen["prompt"] != v4.PROMPT or frozen["model"] != FLASH[0]:
        raise ValueError("Expected the frozen V4 control")
    for i in ids:
        record = frozen["records"][str(i)]
        raw = read(baseline/"tools-v4"/f"q{i:02}.json")
        prior = v4.resolve(raw["raw"], record)
        if (raw["id"] != i or raw["model"] != FLASH[0] or raw["finish_reason"] != "stop"
                or prior["errors"] or prior["decision"] != previous[i-1]["after"]["resolved"]):
            raise ValueError("Baseline action mismatch")
        yield i, record, prior


def search_cases(baseline, path, root, db):
    os.environ.update(HF_HUB_OFFLINE="1", ANONYMIZED_TELEMETRY="False", TOKENIZERS_PARALLELISM="false")
    import chromadb
    from child_search import COLLECTION, ChildIndex
    from english_retrieval import EnglishEmbedding, rerank_children
    from tempfile import TemporaryDirectory
    start = perf_counter()
    groups = {k:{} for k in ("combined","priority","full")}
    report = {}
    with TemporaryDirectory(dir=root) as scratch:
        source = local(path.parent.parent/"chroma")
        copy = shutil.copytree(source, Path(scratch)/"chroma")
        with chromadb.PersistentClient(path=str(copy)) as client:
            collection = client.get_collection(COLLECTION, embedding_function=None)
            index = ChildIndex(SimpleNamespace(connect=lambda: closing(snapshot(path))),
                               collection, EnglishEmbedding(), rerank=rerank_children)
            setup_seconds = perf_counter()-start
            for i, record, prior in baseline_cases(baseline, range(17,25)):
                d = prior["decision"]
                pool = EvidencePool(db, record)
                options, stats = tools.research(pool, db, index, d, section_hint=prior["section_hint"])
                plan = v4.section_plan(record["payload"], prior)
                row = dict(stats=stats, plan=plan, arms={})
                distinct = {}
                for arm in groups:
                    hits = options[arm]
                    step = tools.merge_hits(EvidencePool(db, record), db, d, hits)
                    after = step["after"]
                    entry = dict(ids=[h["child_id"] for h in hits], seconds=step["seconds"],
                                 event=step["event"])
                    if not step.get("no_progress"):
                        entry["group"] = distinct.setdefault(wire(after["payload"]), arm)
                        if entry["group"] == arm:
                            groups[arm][str(i)] = after
                    row["arms"][arm] = entry
                report[str(i)] = row
                print(i, stats["elapsed_ms"], stats["reranked"], stats["mmr"],
                      {k:len(v) for k,v in options.items()},len(distinct),flush=True)
    return groups, dict(setup_seconds=setup_seconds, rows=report)


def visual_cases(baseline, root, db):
    rows, records = {}, {}
    for i, record, prior in baseline_cases(baseline, range(25,33)):
        step = tools.read_visual(EvidencePool(db,record), db, prior["decision"], ROOT/"data"/"uploads")
        freeze(root/f"v{i}.jpg",step["jpeg"])
        rows[str(i)] = {k:step[k] for k in ("source","event","seconds")}
        records[str(i)] = dict(step["after"], jpeg_sha=sha256(step["jpeg"]).hexdigest())
    return {"visual":records},dict(rows=rows)


def run(path, baseline, root, mode, send):
    digest = sha256(path.read_bytes()).hexdigest()
    manifest = root/f"{mode}.json"
    if not manifest.exists():
        with closing(snapshot(path)) as db:
            groups, report = (search_cases(baseline,path,root,db) if mode == "search"
                              else visual_cases(baseline,root,db))
        for name, records in groups.items():
            dest = root/name
            dest.mkdir(exist_ok=True)
            local(dest)
            if any(dest.glob("q*.json")):
                raise ValueError("Output contains unverified predictions")
            freeze(dest/"inputs.json",dict(prompt=PROMPT if mode=="search" else tools.VISUAL_PROMPT,
                                          model=FLASH[0],records=records))
        freeze(manifest,dict(report, groups=list(groups), snapshot=digest))
    meta = read(manifest)
    if meta["snapshot"] != digest:
        raise ValueError("Snapshot changed")
    jobs = []
    for name in meta["groups"]:
        dest = local(root/name)
        data = read(dest/"inputs.json")
        if (data["prompt"] != (PROMPT if mode=="search" else tools.VISUAL_PROMPT)
                or data["model"] != FLASH[0]):
            raise ValueError("Model or prompt changed")
        for n, record in data["records"].items():
            if (dest/f"q{int(n):02}.json").exists():
                continue
            if name == "visual":
                image = local(root/f"v{int(n)}.jpg").read_bytes()
                if sha256(image).hexdigest() != record["jpeg_sha"]:
                    raise ValueError("Unexpected image")
                tag = record["payload"]["read_objects"][0]["id"]
                record["images"] = {tag:image}
            jobs.append((int(n), tools, record, dest))
    print(mode,len(jobs),"pending",flush=True)
    if jobs and send:
        run_jobs(jobs)
        if any(not (dest/f"q{i:02}.json").exists() for i,_,_,dest in jobs):
            raise RuntimeError("Missing API responses, resume with identical inputs")
    if digest != sha256(path.read_bytes()).hexdigest():
        raise RuntimeError("Snapshot changed")
    print("Unchanged snapshot",digest,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot",required=True,type=Path)
    cli.add_argument("--baseline",type=Path,default=ROOT/"tmp"/"t3-2a-v4")
    cli.add_argument("--out",type=Path,default=ROOT/"tmp"/"t3-2b-2-final")
    cli.add_argument("--send",action="store_true")
    cli.add_argument("--mode",choices=["search","visual","both"],default="both")
    args = cli.parse_args()
    path, baseline, root = local(args.snapshot), local(args.baseline), args.out.resolve()
    if root.parent != (ROOT/"tmp").resolve() or root in (baseline,path.parent.parent):
        raise ValueError("Separate output required in experiment tmp")
    root.mkdir(exist_ok=True)
    for mode in ("search","visual"):
        if args.mode in ("both",mode):
            run(path,baseline,root,mode,args.send)


if __name__ == "__main__":
    main()
