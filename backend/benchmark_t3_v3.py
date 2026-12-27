"""Replay the 84 frozen v2 requests without reading any database or running an agent."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from openai import OpenAI
from model_settings import FLASH, OFFICIAL, saved_key
from benchmark_t3_assessment import local, grade, TESTS
from benchmark_t3_compare import one, read
from score_t3_comparison import summarize
from run_experiment import ROOT
from t3_tool_cases import CASES, score
import t3_assessment_v2 as v2
import t3_assessment_v3 as v3

GROUPS = {"original": 52, "tools": 32}


def freeze(baseline, root, *, previous=v2, version=v3, suffixes=("v2", "v3")):
    report = read(baseline/"comparison.json")
    jobs = []
    for group, count in GROUPS.items():
        source, out = baseline/(group+"-"+suffixes[0]), root/(group+"-"+suffixes[1])
        packet = read(source/"inputs.json")
        records = packet["records"]
        previous_rows = report[group]["rows"]
        ids = list(range(1, count+1))
        if (packet["model"] != FLASH[0] or packet["prompt"] != previous.PROMPT or
                set(records) != set(map(str, ids)) or [x["id"] for x in previous_rows] != ids):
            raise ValueError("Incompatible baseline")
        out.mkdir(exist_ok=True)
        local(out)
        next_records = {}
        for i in ids:
            record = records[str(i)]
            prior = read(source/f"q{i:02}.json")
            row = previous_rows[i-1]
            if (prior["id"] != i or prior["model"] != FLASH[0] or prior["finish_reason"] != "stop"
                    or row["question"] != record["payload"]["question"]
                    or json.loads(prior["raw"]) != row["after"]["response"]):
                raise ValueError("Baseline response mismatch")
            new = version.upgrade(record)
            a, b = record["payload"], new["payload"]
            if (any(a[k] != b[k] for k in a if k not in {"candidates","evidence"})
                    or [dict(e, parent=None) for e in a["evidence"]] !=
                       [dict(e, parent=None) for e in b["evidence"]]
                    or [c["id"] for c in a["candidates"]] != [c["id"] for c in b["candidates"]]
                    or any("parent" in e for e in b["evidence"])
                    or any("preview" in c for c in b["candidates"])):
                raise ValueError("Different question, scope, evidence, or exposed preview")
            next_records[str(i)] = new
            if not (out/f"q{i:02}.json").exists():
                jobs.append((i,version,new,out))
        meta = out/"inputs.json"
        inputs = dict(model=FLASH[0], prompt=version.PROMPT, records=next_records)
        if meta.exists():
            if read(meta) != inputs:
                raise ValueError("Use a new output directory after changing the prompt or inputs")
        else:
            if any(out.glob("q*.json")):
                raise ValueError("Unexpected unversioned responses")
            meta.write_text(json.dumps(inputs, ensure_ascii=False), encoding="utf8")
    return jobs


def run_jobs(jobs):
    key = os.getenv("DEEPSEEK_API_KEY") or saved_key(OFFICIAL)
    if not key:
        raise RuntimeError("Missing DeepSeek configuration")
    with OpenAI(api_key=key, base_url=OFFICIAL, max_retries=0, timeout=100) as client:
        one(client, *jobs[0])
        if not (jobs[0][3]/f"q{jobs[0][0]:02}.json").exists():
            raise RuntimeError("First request failed")
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(one, client, *job) for job in jobs[1:]]
            try:
                for future in futures:
                    future.result()
            finally:
                for f in futures:
                    f.cancel()


def evaluate(group, case, data, record, response, version):
    if (response["id"] != case["id"] or response["model"] != FLASH[0]
            or response["finish_reason"] != "stop"):
        raise ValueError("Unexpected model or incomplete response")
    _, errors = version.validate_text(response["raw"], record)
    extra = {}
    if version is not v2:
        final = version.resolve(response["raw"], record)
        extra = dict(raw_errors=errors, changes=final["changes"], resolved=final["decision"],
                     section_hint=final["section_hint"])
        errors = final["errors"]
    try:
        decoded = json.loads(response["raw"])
    except ValueError:
        decoded = {}
    prediction = decoded if isinstance(decoded, dict) else {}
    has_plan = hasattr(version, "section_plan")
    if has_plan:
        extra["section_plan"] = version.section_plan(record["payload"], final)
    def graded(value):
        graded_response = dict(response, raw=json.dumps(value, ensure_ascii=False))
        return grade_output(group, case, data, record, graded_response, value)
    destination, correct, tool, target = graded(prediction)
    if has_plan:
        extra.update(raw_target=target, raw_tool=tool)
        if final["decision"] and not errors:
            destination, correct, tool, target = graded(final["decision"])
    result = dict(correct=correct, tool=tool, target=target, valid=not errors, errors=errors,
                  initial_valid=not response.get("raw_errors", response["errors"]),
                  ready=target and not errors, seconds=response["seconds"], usage=response["usage"],
                  response=prediction, **extra)
    return destination, result


def grade_output(group, case, data, record, response, prediction):
    if group == "original":
        x = grade(response, case)
        correct, tool, target = x["correct"], x["preferred"], x["acceptable"]
        destination = case["acceptable"]
    else:
        correct = prediction.get("sufficient") is False
        try:
            x = score(case, data, record["original"], response)
        except (ValueError, TypeError, AttributeError):
            # Keep unparseable model replies in the denominator.
            x = score(case, data, record["original"], {"raw":"{}", "errors":["invalid_output"]})
        tool, target, destination = x["tool"], x["target"], x["expected"]
    return destination, correct, tool, target


def compare(baseline, root, snapshot, *, previous=v2, version=v3, suffixes=("v2","v3")):
    data = read(local(snapshot))
    old = read(baseline/"comparison.json")
    report = {}
    for group, cases in (("original",read(TESTS/"t3_assessment_labels.json")), ("tools",CASES)):
        if [c["id"] for c in cases] != list(range(1,GROUPS[group]+1)):
            raise ValueError("Missing cases")
        left, right = baseline/(group+"-"+suffixes[0]), root/(group+"-"+suffixes[1])
        before, after = [read(path/"inputs.json")["records"] for path in (left, right)]
        rows = []
        for case in cases:
            i = case["id"]
            row = old[group]["rows"][i-1]
            src, prep = before[str(i)], after[str(i)]
            if (prep != version.upgrade(src) or row["question"] != case.get("question",row["question"])
                    or row["expected"] != case.get("preferred",case.get("action"))):
                raise ValueError("Case mismatch")
            pair = {}
            for name, folder, judge, record in (("before",left,previous,src), ("after",right,version,prep)):
                response = read(folder/f"q{i:02}.json")
                dest, value = evaluate(group, case, data, record, response, judge)
                if dest != row["destination"] or (name == "before" and value != row["after"]):
                    raise ValueError(f"Baseline score changed for {group} {i}")
                pair[name] = value
            rows.append(dict(row, **pair))
        report[group] = dict(rows=rows)
        for name in ("before","after"):
            def effective(row):
                value = row[name]
                if value.get("resolved") and value["valid"]:
                    return dict(value, response=value["resolved"])
                return value
            item = summarize([effective(r) for r in rows])
            if group == "tools":
                item["by_action"] = {a:summarize([effective(r) for r in rows if r["expected"] == a])
                                     for a in dict.fromkeys(r["expected"] for r in rows)}
            report[group][name] = item
    for group in report.values():
        raw_items = []
        for row in group["rows"]:
            result = row["after"]
            match = result.get("raw_target", result["target"])
            raw_items.append(dict(result, target=match, tool=result.get("raw_tool", result["tool"]),
                                  valid=not result["raw_errors"], ready=match and not result["raw_errors"]))
        group["raw_after"] = summarize(raw_items)
    (root/"comparison.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
    return report


def main(*, previous=v2, version=v3, suffixes=("v2","v3"),
         base_dir="t3-2a-comparison", out_dir="t3-2a-v3"):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, default=ROOT/"tmp"/base_dir)
    cli.add_argument("--out", type=Path, default=ROOT/"tmp"/out_dir)
    cli.add_argument("--snapshot", type=Path, help="Frozen T3-1 JSON for offline scoring only")
    cli.add_argument("--send", action="store_true", help="Request only missing predictions")
    args = cli.parse_args()
    baseline, root = local(args.baseline), args.out.resolve()
    if root.parent != (ROOT/"tmp").resolve() or root == baseline:
        raise ValueError("Separate output under experiment tmp required")
    root.mkdir(exist_ok=True)
    versions = dict(previous=previous, version=version, suffixes=suffixes)
    jobs = freeze(baseline,root,**versions)
    print(len(jobs),"pending", flush=True)
    if jobs and args.send:
        run_jobs(jobs)
        jobs = freeze(baseline,root,**versions)
        if jobs:
            raise RuntimeError(f"{len(jobs)} missing predictions")
    if not jobs and args.snapshot:
        result = compare(baseline,root,args.snapshot,**versions)
        for group, item in result.items():
            for name in ("before","after"):
                print(group, name, {k:v for k,v in item[name].items() if k!="by_action"})
        return result


if __name__ == "__main__":
    main()
