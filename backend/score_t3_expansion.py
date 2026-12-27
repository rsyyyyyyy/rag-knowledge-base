"""Offline audit of T17-32. Labels are never imported by the benchmark runner."""
import argparse
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from statistics import mean

from benchmark_t3_expansion import baseline_cases, snapshot, wire, local, ROOT, FLASH, read
from t3_expansion import merge_hits, read_visual, validate_review, VISUAL_PROMPT
from t3_supplement import EvidencePool, PROMPT
from t3_tool_cases import CASES, block
from hierarchy import read_block
import t3_assessment_v4 as v4


def coverage(label, texts):
    """Min prefix with all literal evidence, allowing equivalent sites and multiple children."""
    groups = [label["evidence"], *label.get("alternatives",[])]
    for n in range(1,len(texts)+1):
        for group in groups:
            if all(any(phrase in text for text in texts[:n]) for phrase in group):
                return n
    return None


def measure(rows):
    return dict(calls=len(rows), **{k:sum(r["usage"][k] for r in rows)
                for k in ("prompt_tokens","completion_tokens","total_tokens")},
                seconds=sum(r["seconds"] for r in rows),
                mean_seconds=mean(r["seconds"] for r in rows))


def check(pool, db, dest, i, expected_stop):
    frozen = read(dest/"inputs.json")
    record = frozen["records"][str(i)]
    actual = read(dest/f"q{i:02}.json")
    if (actual["id"] != i or actual["model"] != FLASH[0] or actual["finish_reason"] != "stop"
            or wire(record["payload"]) != wire(pool.current["payload"])
            or record["offsets"] != pool.current["offsets"]
            or frozen["prompt"] != (VISUAL_PROMPT if pool.opened else PROMPT)):
        raise ValueError(f"Replay mismatch at {i}")
    if pool.opened:
        decision, errors = validate_review(actual["raw"],record)
    else:
        resolved = v4.resolve(actual["raw"],record)
        decision, errors = resolved["decision"], resolved["errors"]
    if actual["decision"] != decision or errors != actual["errors"]:
        raise ValueError("Response validation changed")
    refs = {}
    if decision and not errors:
        for uid in dict.fromkeys(r for p in decision["points"] for r in p["refs"]):
            locations = pool.locate(db,uid)
            refs[uid] = [dict(page=s["page_index"]+1, excerpt=s.get("excerpt",""),
                              rects=len(s.get("rects",[]))) for s in locations]
    return dict(verified_refs=refs, usage=actual["usage"], seconds=actual["seconds"],
                decision=decision, errors=errors, expected_stop=expected_stop,
                stop_ok=bool(decision and not errors and decision["sufficient"] == expected_stop))


def audit(db, baseline, search, visuals, original, digest):
    search_meta = read(search/"search.json")
    visual_meta = read(visuals/"visual.json")
    if digest != visual_meta["snapshot"] or digest != search_meta["snapshot"]:
        raise ValueError("Snapshot mismatch")
    labels = {e["id"]:e for k in ("research","visual")
              for e in read(Path(__file__).parent/"tests"/f"t3_{k}_labels.json")}
    rows = []
    for i, seed, prior in baseline_cases(baseline,range(17,33)):
        case = CASES[i-1]
        label = labels[i]
        payload = seed["payload"]
        row = dict(id=i, question=payload["question"], paper=payload["documents"]["D1"],
                   answer=label["answer"], notes=label.get("notes",""))
        if i <= 24:
            record = search_meta["rows"][str(i)]
            wanted = block(original,case["target"])
            row.update(plan=record["plan"], stats=record["stats"], arms={})
            for arm, entry in record["arms"].items():
                pool = EvidencePool(db, seed)
                doc, = pool.versions
                hits = [dict(read_block(db,doc,key),child_id=key,document_id=doc)
                        for key in entry["ids"][:8]]
                if wanted in {b["id"] for b in pool.blocks.values()}:
                    raise ValueError("Held out child already visible")
                step = merge_hits(pool,db,prior["decision"],hits)
                if step.get("no_progress"):
                    row["arms"][arm] = dict(no_progress=True,stop_ok=False)
                    continue
                if entry["event"] != step["event"]:
                    raise ValueError("Unexpected evidence")
                added = [pool.blocks[e] for e in step["event"]["added"]]
                rank = next((n for n,b in enumerate(added,1) if b["id"] == wanted),None)
                covered = coverage(label,[b["content"] for b in added])
                result = check(pool,db,search/entry["group"],i,bool(covered))
                result.update(rank=rank,coverage=covered,group=entry["group"],
                              merge_seconds=entry["seconds"],
                              added=[dict(section=b["section_title"],page=b["page_start"]+1,
                                          content=b["content"]) for b in added])
                row["arms"][arm] = result
        else:
            pool = EvidencePool(db,seed)
            step = read_visual(pool,db,prior["decision"],ROOT/"data"/"uploads")
            obj = pool.current["payload"]["read_objects"][0]
            frozen = read(visuals/"visual"/"inputs.json")["records"][str(i)]
            checksum = sha256(step["jpeg"]).hexdigest()
            if (checksum != frozen["jpeg_sha"] or checksum != sha256((visuals/f"v{i}.jpg").read_bytes()).hexdigest()
                    or step["source"] != visual_meta["rows"][str(i)]["source"]):
                raise ValueError("Visual source mismatch")
            row.update(obj=obj, seconds=visual_meta["rows"][str(i)]["seconds"],
                       target_ok=f'{obj["kind"]} {obj["number"]}' == case["target"],
                       review=check(pool,db,visuals/"visual",i,label.get("sufficient",True)))
        rows.append(row)
    totals = {}
    for arm in ("priority","full","combined"):
        group = [r["arms"][arm] for r in rows[:8] if not r["arms"][arm].get("no_progress")]
        totals[arm] = dict(**measure(group),stop=sum(r["stop_ok"] for r in group),
            **{f"{key}_{n}":sum((r[key] or 99)<=n for r in group)
               for n in (1,3) for key in ("rank","coverage")})
    primary = [r["arms"]["combined"] for r in rows[:8]] + [r["review"] for r in rows[8:]]
    totals["primary"] = dict(**measure([r for r in primary if "usage" in r]),
                             stop=sum(r["stop_ok"] for r in primary))
    return dict(rows=rows, totals=totals, snapshot=digest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot",type=Path,required=True)
    cli.add_argument("--baseline",type=Path,default=ROOT/"tmp"/"t3-2a-v4")
    cli.add_argument("--search",type=Path,default=ROOT/"tmp"/"t3-2b-2-final")
    cli.add_argument("--visual",type=Path)
    args = cli.parse_args()
    path = local(args.snapshot)
    original = read(local(path.parent.parent.with_suffix(".json")))
    digest = sha256(path.read_bytes()).hexdigest()
    with closing(snapshot(path)) as db:
        results = audit(db,local(args.baseline),local(args.search),local(args.visual or args.search),
                        original,digest)
    if digest != sha256(path.read_bytes()).hexdigest():
        raise RuntimeError("Snapshot changed")
    (local(args.visual or args.search)/"audit.json").write_text(wire(results),encoding="utf8")
    print(wire(results["totals"]))
