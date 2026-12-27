"""Replay T3-1 snapshots against DeepSeek. No agent tools are imported or executed.

python benchmark_t3_assessment.py F:/rag-kb-experiment/tmp/t3-snapshot-....json --catalog <snapshot-library.sqlite3>
The optional snapshot catalog provides only section labels, lengths and visual handles.
Run output stays in the experiment tmp directory, outside the repository.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from time import perf_counter, time
from types import SimpleNamespace

from openai import OpenAI, APIError
from model_settings import saved_key, OFFICIAL, FLASH
from run_experiment import ROOT
from t3_assessment import prepare, assess, PROMPT

TESTS = Path(__file__).parent / "tests"


def local(path):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to((ROOT/"tmp").resolve()):
        raise ValueError("Only an experiment snapshot under tmp is allowed")
    return path


def load_json(path):
    return Path(path).read_text(encoding="utf8")


def metadata(snapshot, chunks):
    """Join existing IDs only. Never query article text, parents, embeddings or the live database."""
    extra, headings = {}, {}
    if snapshot is None:
        for c in chunks.values():
            labels = headings.setdefault(c["paper"], [])
            if c["section"] not in labels:
                labels.append(c["section"])
        return extra, {d: [(s,s) for s in ss] for d,ss in headings.items()}
    path = local(snapshot)
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        for key, parent, tokens, doc in db.execute("""
                SELECT b.id,b.parent_block_id,p.token_count,s.doc_id FROM reading_blocks b
                JOIN reading_blocks p ON p.id=b.parent_block_id
                JOIN document_sections s ON s.id=b.section_id"""):
            if key in chunks:
                if chunks[key]["parent"] != parent:
                    raise ValueError("Snapshot parent mismatch")
                extra[key] = dict(parent_tokens=tokens, document_id=doc, objects=[])
        if len(extra) != len(chunks):
            raise ValueError("Snapshot and JSON differ")
        for key, doc, title in db.execute("SELECT id,doc_id,title FROM document_sections ORDER BY position"):
            headings.setdefault(doc, []).append((key, title))
        for key, oid, kind, num, page in db.execute("""
                SELECT l.block_id,v.id,v.kind,v.number,v.page_index FROM block_visual_links l
                JOIN visual_objects v ON l.object_id=v.id ORDER BY v.page_index,v.position,v.id"""):
            if key in extra:
                extra[key]["objects"].append(dict(id=oid, kind=kind, number=num, page_index=page))
    return extra, headings


def inputs(src, snapshot):
    data = json.loads(load_json(local(src)))
    fixtures = json.loads(load_json(TESTS/"t3_questions.json"))
    chunks = data["chunks"]
    extra, headings = metadata(snapshot, chunks)
    records = {}
    for n, (t, fixture) in enumerate(zip(data["tests"], fixtures, strict=True), 1):
        if (t["question"], t["paper"]) != (fixture["question"], fixture["paper"]):
            raise ValueError("Question order mismatch")
        group, = t["groups"]
        ordered = group["stages"]["mmr"]
        if len(ordered) > 16 or not 0 < group["limit"] <= len(ordered):
            raise ValueError("Expected the standard T3-1 first pass")
        hits = []
        for key in ordered:
            c = chunks[key]
            ranks = {l: group["stages"][l].index(key)+1 for l in ("vector","lexical")
                     if key in group["stages"][l]}
            hit = dict(filename=c["paper"], document_id=c["paper"], child_id=key,
                       parent_block_id=c["parent"], section_title=c["section"], page_start=c["page"]-1,
                       rank_signals=ranks, content=c["content"], tokens=c["tokens"])
            hit.update(extra.get(key, {}))
            hits.append(hit)
        section = fixture.get("section")
        if section:
            # Offer only sections represented in the already scoped retrieval.
            titles = {h["section_title"] for h in hits}
            outline = {d: [(k,s) for k,s in labels if s in titles] for d,labels in headings.items()}
        else:
            outline = headings
        batch = SimpleNamespace(candidates=hits, first=hits[:group["limit"]], reserve=hits[group["limit"]:],
                                query=group["query"], keywords=group["keywords"])
        payload, handles = prepare(t["question"], batch, outline, section)
        records[n] = {"payload": payload, "handles": handles}
    return records


def request(client, model, n, row):
    start = perf_counter()
    record = dict(id=n, start=time(), requested_model=model)
    try:
        response = assess(client, model, row["payload"])
    except APIError as e:
        return dict(record, end=time(), error=type(e).__name__, status=e.status_code if hasattr(e,"status_code") else None)
    return dict(record, end=time(), seconds=perf_counter()-start, **response)


def grade(record, label):
    """Preferred action and acceptable alternative are separate. Does not verify semantic entailment."""
    # A malformed quotation does not erase the prediction. Never treat this as a validated action.
    try:
        decision = json.loads(record["raw"])
    except (ValueError, KeyError, TypeError):
        decision = {}
    if not isinstance(decision, dict):
        decision = {}
    action = decision.get("action")
    if not isinstance(action, str):
        action = None
    expected = label["preferred"]
    supported = expected == "finish"
    allowed = label["acceptable"]
    targets = decision.get("targets")
    targets = {t for t in targets if isinstance(t, str)} if isinstance(targets, list) else set()
    acceptable = action in allowed and (not allowed[action] or bool(targets.intersection(allowed[action])))
    return dict(expected_sufficient=supported, correct=decision.get("sufficient") is supported,
                preferred=action == expected, acceptable=acceptable,
                validated=bool(record.get("decision")) and not record.get("errors"))


def summarize(out):
    """Scoring is offline and separate from model inputs. Never retry or call a tool here."""
    from statistics import median
    labels = json.loads(load_json(TESTS/"t3_assessment_labels.json"))
    items = []
    for label in labels:
        path = out / f"q{label['id']:02}.json"
        if path.exists():
            r = json.loads(load_json(path))
            items.append(dict(id=label["id"], **grade(r, label), seconds=r["seconds"],
                              start=r["start"], end=r["end"], usage=r["usage"]))
    if not items:
        return
    times = sorted(i["seconds"] for i in items)
    stats = {k: sum(i[k] for i in items) for k in ("correct","preferred","acceptable","validated")}
    stats["needs_more"] = sum(not i["expected_sufficient"] for i in items)
    stats["detected"] = sum(not i["expected_sufficient"] and i["correct"] for i in items)
    stats["tool_preferred"] = sum(not i["expected_sufficient"] and i["preferred"] for i in items)
    stats["tool_acceptable"] = sum(not i["expected_sufficient"] and i["acceptable"] for i in items)
    stats["tokens"] = {k: sum(i["usage"][k] for i in items)
                       for k in ("prompt_tokens","completion_tokens","total_tokens")}
    stats.update(count=len(times), mean=sum(times)/len(times), median=median(times),
                 p95=times[(95*len(times)-1)//100], wall=max(i["end"] for i in items)-min(i["start"] for i in items))
    (out/"summary.json").write_text(json.dumps(dict(stats=stats, items=items), indent=2), encoding="utf8")
    print(json.dumps(stats))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--model", choices=FLASH, default=FLASH[0])
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--out", default="t3-2a")
    args = parser.parse_args()
    records = inputs(args.source, args.catalog)
    out = (ROOT/"tmp"/args.out).resolve()
    if out.parent != (ROOT/"tmp").resolve():
        raise ValueError("Invalid output folder")
    out.mkdir(exist_ok=True)
    fingerprint = sha256(json.dumps([args.model, PROMPT, records], sort_keys=True).encode()).hexdigest()
    meta = out/"inputs.json"
    if meta.exists():
        if json.loads(load_json(meta))["fingerprint"] != fingerprint:
            raise ValueError("Inputs changed. Use a new output folder.")
    else:
        meta.write_text(json.dumps(dict(fingerprint=fingerprint, records=records, prompt=PROMPT),
                                   ensure_ascii=False), encoding="utf8")
    requested = set(args.ids or records)
    if requested - records.keys():
        raise ValueError("Unknown test id")
    pending = [n for n in sorted(requested) if not (out/f"q{n:02}.json").exists()]
    if not pending:
        summarize(out)
        print("Finished. No additional requests.")
        return
    key = os.getenv("DEEPSEEK_API_KEY") or saved_key(OFFICIAL)
    if not key:
        raise RuntimeError("DeepSeek is not configured")
    with OpenAI(api_key=key, base_url=OFFICIAL, timeout=100, max_retries=0) as client:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            jobs = [executor.submit(request, client, args.model, n, records[n]) for n in pending]
            for job in as_completed(jobs):
                rec = job.result()
                n = rec["id"]
                if rec.get("error"):
                    print(n, rec["error"], rec["status"], flush=True)
                    if rec["status"] in (401,402,403,404):
                        for other in jobs:
                            other.cancel()
                        raise RuntimeError("Model access failed")
                    continue
                f = out/f"q{n:02}.json"
                temp = f.with_suffix(".tmp")
                temp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf8")
                temp.replace(f)
                print(n, rec["model"], rec["usage"].get("total_tokens"), round(rec["seconds"],2),
                      rec["finish_reason"], len(rec["errors"]), flush=True)
    summarize(out)


if __name__ == "__main__":
    run()
