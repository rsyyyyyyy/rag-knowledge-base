"""Run one independent T3-2B-3A case from a frozen pre-assessment seed.

Only --send creates a run folder, opens a vector copy and calls DeepSeek.
Use a fresh --out under the experiment tmp folder for each additional trial.
"""
import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from benchmark_t3_assessment import local
from model_settings import FLASH, OFFICIAL, saved_key
from run_experiment import ROOT
from t3_supplement import EvidencePool


def snapshot(path):
    # The other benchmark runners transitively import scoring fixtures.
    # Keep this run isolated from all labels and historical responses.
    path = local(path)
    wal = path.with_name(path.name + "-wal")
    if (path.name != "library.sqlite3" or not path.is_file()
            or (wal.exists() and wal.stat().st_size)):
        raise ValueError("Expected a checkpointed experiment snapshot")
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA query_only=ON")
    return db


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def run(db, path, vectors, uploads, seed, case, dest, digest):
    os.environ.update(HF_HUB_OFFLINE="1", ANONYMIZED_TELEMETRY="False",
                      TOKENIZERS_PARALLELISM="false")
    import chromadb
    from child_search import COLLECTION, ChildIndex
    from english_retrieval import EnglishEmbedding, rerank_children
    from openai import APIError, OpenAI
    from t3_loop import run_loop

    key = os.getenv("DEEPSEEK_API_KEY") or saved_key(OFFICIAL)
    if not key:
        raise RuntimeError("Missing DeepSeek configuration")
    dest.mkdir(exist_ok=True)
    if any(local(dest).iterdir()):
        raise FileExistsError("Output exists or run in progress. Choose a fresh --out.")
    # Exclusive creation also prevents a second invocation racing the first one.
    with (dest/"steps.jsonl").open("x", encoding="utf8") as log:
        def callback(step):
            log.write(compact(step)+"\n")
            log.flush()
            fields = {k:step[k] for k in ("round","action","targets","why","errors") if k in step}
            print(compact(fields), flush=True)

        seed_sha = sha256(compact(seed).encode()).hexdigest()
        setup = perf_counter()
        with TemporaryDirectory(dir=dest,ignore_cleanup_errors=True) as scratch:
            copy = shutil.copytree(vectors, Path(scratch)/"chroma")
            with chromadb.PersistentClient(path=str(copy)) as chroma, \
                    OpenAI(api_key=key, base_url=OFFICIAL, max_retries=0, timeout=100) as client:
                collection = chroma.get_collection(COLLECTION, embedding_function=None)
                index = ChildIndex(SimpleNamespace(connect=lambda: closing(snapshot(path))),
                                   collection, EnglishEmbedding(), rerank=rerank_children)
                start = perf_counter()
                try:
                    result = run_loop(db, seed, index, uploads, client, FLASH[0], on_step=callback)
                except APIError as exc:
                    raise RuntimeError(f"DeepSeek request failed ({getattr(exc, 'status_code', None)})") from None
                result.update(case=case, model=FLASH[0], setup_seconds=start-setup,
                              wall_seconds=perf_counter()-start, snapshot_sha256=digest,
                              seed_sha256=seed_sha)
                if sha256(path.read_bytes()).hexdigest() != digest:
                    raise RuntimeError("Snapshot changed during run")
                with (dest/"trace.json").open("x", encoding="utf8") as output:
                    output.write(compact(result))
                del index, collection
    print("Trace", dest/"trace.json", "wall seconds", round(result["wall_seconds"], 3))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", type=Path, required=True)
    cli.add_argument("--case", type=int, default=29, choices=range(1,33))
    cli.add_argument("--out", type=Path, default=ROOT/"tmp"/"t3-2b-3a")
    cli.add_argument("--send", action="store_true")
    args = cli.parse_args()
    path, dest = local(args.snapshot), args.out.resolve()
    source = local(ROOT/"tmp"/"t3-2a-v4"/"tools-v4"/"inputs.json")
    vectors = local(path.parent.parent/"chroma")
    uploads = ROOT/"data"/"uploads"
    if (dest.parent != (ROOT/"tmp").resolve() or dest in path.parents or dest in source.parents
            or dest in vectors.parents or dest == vectors):
        raise ValueError("Use a separate output folder directly under experiment tmp")
    if (not local(vectors/"chroma.sqlite3").is_file() or not uploads.is_dir()
            or uploads.resolve() != uploads.absolute()):
        raise ValueError("Expected experimental vectors and local uploads")
    seed = json.loads(source.read_text(encoding="utf8"))["records"][str(args.case)]
    with closing(snapshot(path)) as db:
        EvidencePool(db, seed)
        digest = sha256(path.read_bytes()).hexdigest()
        print(f"T{args.case}", seed["payload"]["question"], "snapshot", digest, flush=True)
        if args.send:
            run(db, path, vectors, uploads, seed, args.case, dest, digest)


if __name__ == "__main__":
    main()
