"""Offline score for frozen T3-2B-1 responses. Never sends a request."""
import argparse
from contextlib import closing
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from benchmark_t3_assessment import TESTS, local
from benchmark_t3_compare import read
from benchmark_t3_supplement import replay, snapshot, wire
from pdf_evidence import token_count
from run_experiment import ROOT
from t3_tool_cases import CASES, block
from t3_supplement import PROMPT
import t3_assessment_v4 as v4


def joined_ranges(pairs):
    """For scoring, join only adjacent slices of the same physical child."""
    output = []
    for lo,hi in sorted(pairs):
        if output and lo <= output[-1][1]:
            output[-1][1] = max(hi,output[-1][1])
        else:
            output.append([lo,hi])
    return output


def count(texts):
    return dict(chars=sum(map(len,texts)), tokens=sum(map(token_count,texts)), children=len(texts))


def sections(pool, offsets):
    groups = {}
    for eid,lo,hi in offsets.values():
        groups.setdefault(eid,[]).append((lo,hi))
    return {eid:[(a,b,pool.blocks[eid]["content"][a:b]) for a,b in joined_ranges(pairs)]
            for eid,pairs in groups.items()}


def checked_response(path, prepared):
    response = read(path)
    if response["finish_reason"] != "stop":
        raise ValueError("Incomplete response")
    decision, errors = v4.validate_text(response["raw"], prepared)
    if errors != response["raw_errors"] or not decision:
        raise ValueError("Frozen verification mismatch")
    return response


def located(db, pool, record, uid):
    eid,a,b = record["offsets"][uid]
    src = pool.blocks[eid]
    spans = pool.locate(db,uid)
    return dict(id=uid, text=src["content"][a:b],
                locations=[dict(chunk=s["chunk_id"], start=s["excerpt_start"], end=s["excerpt_end"],
                                page=s["page_index"]+1 if "page_index" in s else None,
                                rectangles=len(s["rects"])) for s in spans])


def metrics(responses):
    seconds = [x["seconds"] for x in responses]
    return dict(count=len(seconds), seconds=sum(seconds), mean=mean(seconds), median=median(seconds),
                wall=max(x["end"] for x in responses)-min(x["start"] for x in responses),
                **{k:sum(x["usage"][k] for x in responses)
                   for k in ("prompt_tokens","completion_tokens","total_tokens")})


def score(baseline, root, db, data):
    labels = read(TESTS/"t3_supplement_labels.json")
    if [x["id"] for x in labels] != list(range(1,17)):
        raise ValueError("Require 16 independent evidence labels")
    packets = {k:read(root/k/"inputs.json") for k in ("merged","control")}
    timing = read(root/"timing.json")
    rows, old, merged, control, paid = [], [], [], [], []
    for i,pool,result,first in replay(db,baseline):
        case, label = CASES[i-1], labels[i-1]
        stem = str(i)
        prior = pool.seed["payload"]
        after, before = result["after"], result["before"]
        if case["question"] != prior["question"] or case["action"] != result["event"]["action"]:
            raise ValueError("Wrong question or action")
        changed = wire(before["payload"]) != wire(after["payload"])
        arms = {}
        for name, rec in (("merged",after),("control",before)):
            key = name if name == "merged" or changed else "merged"
            packet = packets[key]
            if packet["prompt"] != PROMPT or wire(packet["records"][stem]["payload"]) != wire(rec["payload"]):
                raise ValueError("Different experiment inputs")
            r = checked_response(root/key/f"q{i:02}.json",rec)
            if r["id"] != i or r["model"] != packet["model"]:
                raise ValueError("Response ID or model mismatch")
            arms[name] = r
        old.append(first)
        post = arms["merged"]
        merged.append(post)
        control.append(arms["control"])
        if changed:
            paid.append(arms["control"])
        # Held-out child IDs and gold quotes enter only here, after inference.
        expected = block(data,case.get("held",case["target"]))
        target = next((e for e,b in pool.blocks.items() if b["id"]==expected),None)
        gold = label["evidence"]
        initial = [e["text"] for e in pool.seed["original"]["payload"]["evidence"]]
        if any(q in t for q in gold for t in initial):
            raise ValueError("Gold already present in initial evidence")
        all_parts = sections(pool, after["offsets"])
        refs = list(dict.fromkeys(uid for p in post["decision"]["points"] for uid in p["refs"]))
        cited_parts = sections(pool, {uid:after["offsets"][uid] for uid in refs})
        kept = [any(q in part for _,_,part in all_parts.get(target,[])) for q in gold]
        cited = [any(q in part for _,_,part in cited_parts.get(target,[])) for q in gold]
        start = perf_counter()
        citations = [located(db,pool,after,uid) for uid in refs]
        locate_ms = (perf_counter()-start)*1000
        source = {b["id"]:b["content"] for b in pool.blocks.values()}
        extra = [source[k] for k in result["selected_ids"]]
        sizes = dict(first=count(initial), naive=count(initial+extra), unique=count(list(source.values())),
                     merged=count(["".join(t for _,_,t in slices) for slices in all_parts.values()]))
        start_ids = {e["id"] for e in prior["evidence"]}
        sizes["first_merged"] = count(["".join(t for _,_,t in slices)
                                       for eid,slices in all_parts.items() if eid in start_ids])
        blocks = [dict(eid=eid,id=b["id"],doc=b["doc_id"],version=b["version_id"],generation=b["generation"],
                       section=b["section_title"],page=b["page_start"]+1 if b["page_start"] is not None else None,
                       end_page=b["page_end"]+1 if b["page_end"] is not None else None, start=b["start_char"],
                       text=b["content"],kept=[[a,z] for a,z,_ in all_parts.get(eid,[])])
                  for eid,b in pool.blocks.items()]
        rows.append(dict(id=i,question=prior["question"],paper=list(prior["documents"].values()),
                         event=result["event"], first=first, merged=post, control=arms["control"],
                         timing=timing[stem],locate_ms=locate_ms,sizes=sizes, separate=changed,
                         blocks=blocks,expected=label,gold_eid=target,found=bool(target) and all(kept),
                         cited=cited, citations=citations, requested=result["selected_ids"]))
    return dict(rows=rows, baseline=metrics(old), merged=metrics(merged), control=metrics(control),
                actual=metrics(merged+paid), extra=metrics(paid) if paid else None,
                stages={s:{k:sum(row["sizes"][s][k] for row in rows) for k in ("chars","tokens","children")}
                        for s in ("first","first_merged","naive","unique","merged")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot",required=True,type=Path)
    parser.add_argument("--baseline",type=Path,default=ROOT/"tmp"/"t3-2a-v4")
    parser.add_argument("--out",type=Path,default=ROOT/"tmp"/"t3-2b-1")
    args = parser.parse_args()
    root = local(args.out)
    with closing(snapshot(args.snapshot)) as db:
        result = score(local(args.baseline),root,db,
                       read(local(args.snapshot.parent.parent.with_suffix(".json"))))
    (root/"results.json").write_text(wire(result),encoding="utf8")
    print({k:v for k,v in result.items() if k!="rows"})
    print("Held-out evidence recovered",sum(r["found"] for r in result["rows"]))
    print("Exact citation coverage",sum(all(r["cited"]) for r in result["rows"]))
