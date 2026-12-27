"""Offline comparison of the frozen responses. Never makes model requests."""
import argparse
from collections import Counter
from statistics import median
import json
from pathlib import Path

from benchmark_t3_assessment import TESTS, grade, local
from benchmark_t3_compare import read
from t3_tool_cases import CASES, score
from t3_assessment import validate_text as validate_v1
from t3_assessment_v2 import validate_text as validate_v2


def summarize(rows):
    seconds = [row["seconds"] for row in rows]
    counts = {field: sum(row[field] for row in rows)
              for field in ("correct", "tool", "target", "initial_valid", "valid", "ready")}
    counts["actions"] = dict(Counter(row["response"].get("action") for row in rows))
    counts["tokens"] = {k:sum(row["usage"][k] for row in rows)
                        for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return dict(count=len(rows), **counts, seconds=sum(seconds), mean=sum(seconds)/len(rows),
                median=median(seconds), p95=sorted(seconds)[(len(seconds)*95-1)//100])


def compare(source, baseline, root):
    data = read(local(source))
    labels = read(TESTS/"t3_assessment_labels.json")
    report = {}
    for group, left, right in (("original", local(baseline),root/"original-v2"),
                               ("tools",root/"tools-v1",root/"tools-v2")):
        old, new = (read(folder/"inputs.json")["records"] for folder in (left,right))
        rows = []
        expected = labels if group=="original" else CASES
        if len(expected)!=len(old) or len(old)!=len(new):
            raise ValueError("Missing test inputs")
        for case in expected:
            i = case["id"]
            src, prep = old[str(i)], new[str(i)]
            if src != prep["original"]:
                raise ValueError("Different evidence")
            pair = {}
            for name,folder in (("before",left),("after",right)):
                r = read(folder/f"q{i:02}.json")
                if r["id"]!=i or r["finish_reason"]!="stop":
                    raise ValueError("Incomplete response")
                try:
                    prediction = json.loads(r["raw"])
                except ValueError:
                    prediction = {}
                if name == "before":
                    _, errors = validate_v1(r["raw"], src["payload"])
                else:
                    _, errors = validate_v2(r["raw"], prep)
                if group=="original":
                    x = grade(r,case)
                    correct,tool,target = x["correct"],x["preferred"],x["acceptable"]
                    destination = case["acceptable"]
                else:
                    x = score(case,data,src,r)
                    correct = prediction.get("sufficient") is False
                    tool,target = x["tool"],x["target"]
                    destination = x["expected"]
                pair[name] = dict(correct=correct, tool=tool, target=target, initial_valid=not r["errors"],
                                  valid=not errors, errors=errors, ready=target and not errors,
                                  seconds=r["seconds"], usage=r["usage"], response=prediction)
            rows.append(dict(id=i, question=src["payload"]["question"], destination=destination,
                             expected=case.get("action",case.get("preferred")), **pair))
        report[group] = dict(rows=rows)
        for name in ("before","after"):
            report[group][name] = summarize([r[name] for r in rows])
            if group=="tools":
                report[group][name]["by_action"] = {a:summarize([r[name] for r in rows if r["expected"]==a])
                                                     for a in dict.fromkeys(r["expected"] for r in rows)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--baseline",type=Path, required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    root = local(args.out)
    output = compare(args.source,args.baseline,root)
    for group, items in output.items():
        for version in ("before","after"):
            print(group,version,{k:v for k,v in items[version].items() if k!="by_action"})
    (root/"comparison.json").write_text(json.dumps(output,ensure_ascii=False), encoding="utf8")
