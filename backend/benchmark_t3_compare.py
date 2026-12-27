"""Compare two assessment prompts with fixed T3-1 evidence, without a tool executor."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from time import time, perf_counter

from openai import OpenAI, APIError
from model_settings import saved_key, OFFICIAL, FLASH
from run_experiment import ROOT
from benchmark_t3_assessment import local, TESTS, inputs
import t3_assessment as v1
import t3_assessment_v2 as v2


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def families(snapshot):
    """Read adjacency and short leading previews from child rows of a private snapshot only."""
    index = {}
    with closing(sqlite3.connect(local(snapshot).as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        for doc, parent, key, title, prefix in db.execute("""
            SELECT s.doc_id,b.parent_block_id,b.id,s.title,
                   substr(b.content,1,min(120,length(b.content)/2))
            FROM reading_blocks b JOIN document_sections s
              ON b.section_id=s.id AND b.generation=s.generation
            WHERE b.parent_block_id IS NOT NULL ORDER BY b.start_char,b.id"""):
            index.setdefault((doc, parent), []).append(dict(
                id=key, section=title, preview=" ".join(prefix.split())+"…"))
    return index


def one(client, n, version, record, dest):
    path = dest / f"q{n:02}.json"
    if path.exists():
        return
    start = perf_counter()
    r = dict(id=n, start=time())
    try:
        result = version.assess(client, FLASH[0], record["payload"] if version is v1 else record)
    except APIError as exc:
        print(n, type(exc).__name__, getattr(exc,"status_code",None), flush=True)
        if getattr(exc, "status_code", None) in (401, 402, 403, 404, 429):
            raise RuntimeError("Model request rejected") from None
        return
    r.update(result, seconds=perf_counter()-start, end=time())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(r,ensure_ascii=False), encoding="utf8")
    tmp.replace(path)
    print(version.__name__, n, result["usage"].get("total_tokens"), len(r["errors"]), flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--set", choices=("original","tools"), required=True)
    parser.add_argument("--out", default="t3-2a-comparison")
    parser.add_argument("--send", action="store_true", help="Issue actual DeepSeek requests for missing cases")
    args = parser.parse_args()
    root = (ROOT/"tmp"/args.out).resolve()
    if root.parent != (ROOT/"tmp").resolve():
        raise ValueError("Output must be a new folder in experiment tmp")
    root.mkdir(exist_ok=True)
    baseline = local(args.baseline)
    frozen = read(baseline / "inputs.json")
    original = inputs(args.source, args.catalog)
    if frozen["prompt"] != v1.PROMPT or json.loads(json.dumps(original)) != frozen["records"]:
        raise ValueError("Previous input set does not match")
    if args.set == "original":
        records = original
        for n in records:
            rec = read(baseline/f"q{n:02}.json")
            if rec["id"] != n or rec["model"] != FLASH[0] or rec["finish_reason"] != "stop":
                raise ValueError("Invalid baseline")
    else:
        from t3_tool_cases import build
        records = build(original, read(local(args.source)), args.catalog)
    index = families(args.catalog)
    versions = [v2] if args.set == "original" else [v1,v2]
    jobs = []
    for version in versions:
        dest = root/(args.set+("-v1" if version is v1 else "-v2"))
        dest.mkdir(exist_ok=True)
        prepared = {n:(r if version is v1 else v2.upgrade(r,index)) for n,r in records.items()}
        data = dict(prompt=version.PROMPT, records=prepared, model=FLASH[0])
        serial = json.dumps(data,ensure_ascii=False)
        meta = dest/"inputs.json"
        if meta.exists():
            if sha256(meta.read_bytes()).digest()!=sha256(serial.encode()).digest():
                raise ValueError("Different experiment. Choose a new output name.")
        else:
            meta.write_text(serial,encoding="utf8")
        jobs.extend((n,version,row,dest) for n,row in prepared.items() if not (dest/f"q{n:02}.json").exists())
    print(len(jobs), "pending",flush=True)
    if not args.send or not jobs:
        return
    key = os.getenv("DEEPSEEK_API_KEY") or saved_key(OFFICIAL)
    if not key:
        raise RuntimeError("Missing DeepSeek configuration")
    with OpenAI(api_key=key,base_url=OFFICIAL,max_retries=0,timeout=100) as client:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(one, client, *job) for job in sorted(jobs,key=lambda job:job[0])]
            try:
                for future in as_completed(futures):
                    future.result()
            except Exception:
                for f in futures:
                    f.cancel()
                raise


if __name__ == "__main__":
    run()
