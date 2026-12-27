"""T3-2B-1 paired replay from experiment tmp only. --send enables paid re-assessment."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from benchmark_t3_assessment import local
from benchmark_t3_compare import read
from benchmark_t3_v3 import run_jobs
from model_settings import FLASH
from pdf_evidence import token_count
from run_experiment import ROOT
import t3_assessment_v4 as v4
import t3_supplement as tools


def wire(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def snapshot(path):
    path = local(path)
    if path.name != "library.sqlite3" or not path.is_file():
        raise ValueError("Expected an offline experiment snapshot")
    wal = path.with_name(path.name+"-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Only checkpointed snapshots are supported")
    db = sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA query_only=ON")
    return db


def replay(db, baseline):
    frozen = read(baseline/"tools-v4"/"inputs.json")
    previous = read(baseline/"comparison.json")["tools"]["rows"]
    if frozen["prompt"] != v4.PROMPT or frozen["model"] != FLASH[0]:
        raise ValueError("Expected the frozen V4 control")
    for i in range(1,17):
        record = frozen["records"][str(i)]
        raw = read(baseline/"tools-v4"/f"q{i:02}.json")
        prior = v4.resolve(raw["raw"], record)
        if (raw["id"] != i or raw["model"] != FLASH[0] or raw["finish_reason"] != "stop"
                or prior["errors"] or prior["decision"] != previous[i-1]["after"]["resolved"]):
            raise ValueError("Baseline action mismatch")
        start = perf_counter()
        pool = tools.EvidencePool(db,record)
        data = pool.execute(db,prior["decision"])
        data["pool_seconds"] = perf_counter()-start
        yield i, pool, data, raw


def prepare(db, baseline, root):
    groups = {"merged":{}, "control":{}}
    timing = {}
    for i, _, result, _ in replay(db, baseline):
        timing[str(i)] = {k:result[k] for k in ("pool_seconds","seconds")}
        groups["merged"][str(i)] = result["after"]
        if wire(result["before"]["payload"]) != wire(result["after"]["payload"]):
            groups["control"][str(i)] = result["before"]
    jobs = []
    for label, records in groups.items():
        out = root/label
        out.mkdir(exist_ok=True)
        local(out)
        path = out/"inputs.json"
        serial = wire(dict(prompt=tools.PROMPT, model=FLASH[0], records=records))
        if path.exists():
            if path.read_text(encoding="utf8") != serial:
                raise ValueError("Different inputs. Use a new output folder.")
        elif any(out.glob("q*.json")):
            raise ValueError("Predictions present without matching inputs")
        else:
            path.write_text(serial, encoding="utf8")
        jobs.extend((int(n),tools,record,out) for n,record in records.items()
                    if not (out/f"q{int(n):02}.json").exists())
    path = root/"timing.json"
    if not path.exists():
        path.write_text(wire(timing), encoding="utf8")
    return jobs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot",required=True,type=Path)
    cli.add_argument("--baseline",type=Path,default=ROOT/"tmp"/"t3-2a-v4")
    cli.add_argument("--out",type=Path,default=ROOT/"tmp"/"t3-2b-1")
    cli.add_argument("--send",action="store_true")
    args = cli.parse_args()
    baseline, root = local(args.baseline), args.out.resolve()
    if root.parent != (ROOT/"tmp").resolve() or root == baseline:
        raise ValueError("Separate output required in experiment tmp")
    root.mkdir(exist_ok=True)
    digest = sha256(local(args.snapshot).read_bytes()).hexdigest()
    with closing(snapshot(args.snapshot)) as db:
        jobs = prepare(db,baseline,root)
    print(len(jobs),"missing post-read predictions",flush=True)
    if args.send and jobs:
        run_jobs(jobs)
    if sha256(local(args.snapshot).read_bytes()).hexdigest() != digest:
        raise RuntimeError("Snapshot changed")
    print("Unchanged snapshot",digest,flush=True)
    if args.send and any(not (out/f"q{i:02}.json").exists() for i,_,_,out in jobs):
        raise RuntimeError("Missing API responses. Resume with identical inputs.")


if __name__ == "__main__":
    main()
