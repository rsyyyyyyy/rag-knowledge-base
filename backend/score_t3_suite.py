"""Offline scoring for benchmark_t3_suite.py. No application, model or database access.

python score_t3_suite.py RUN --template > ...  (or --template-file PATH)
Review each terminal result and evidence against cases.json, fill passed and note
in RUN/reviews.json, then run python score_t3_suite.py RUN. Reviews are tied to
the full trace, not just question numbers. A rejected draft is never an answer.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median

from t3_loop_policy import _tokens

TOOLS = {"read_parent", "read_visual", "read_candidates", "search_evidence"}
GROUPS = ("single", "pair", "deep", "absent", "conflict")
USAGE = ("prompt_tokens", "completion_tokens", "total_tokens")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _dispatches(step, query):
    """Yield one set of deduplication keys per actual tool execution."""
    action = step["action"]
    keys = step["operation_keys"]
    if not keys or step["errors"]:
        raise ValueError("Invalid execution log")
    if action == "read_visual":
        # Legacy traces contain exactly one visual key and no split log.
        if not isinstance(keys, list) or not all(isinstance(k, str) and k for k in keys):
            raise ValueError("Invalid visual keys")
        if "operations" in step:
            operations = step["operations"]
            if not isinstance(operations, list) or len(operations) != len(keys):
                raise ValueError("Wrong visual dispatch count")
            for op, key in zip(operations, keys):
                targets = op.get("targets") if isinstance(op, dict) else None
                if (not isinstance(targets, list) or len(targets) != 1
                        or targets[0] not in step["targets"] or op.get("operation_keys") != [key]):
                    raise ValueError("Mismatched visual dispatch")
        elif len(keys) != 1:
            raise ValueError("Missing visual dispatch log")
        for key in keys:
            yield {(action, key)}
    elif action == "search_evidence":
        # Scope includes the version, section constraints and priority section.
        yield {(action, tuple(keys), query)}
    else:
        # A single read_candidates call can retrieve several child blocks.
        yield {(action, key) for key in keys}


def count_tools(steps):
    """Within one question, count calls (not chunks) and proposals separately."""
    dispatched, proposed = set(), set()
    result = Counter()
    for step in steps:
        action = step["action"]
        if action not in TOOLS:
            continue
        result["proposals"] += 1
        query = _tokens(step["decision"]["query"]) if action == "search_evidence" else ()
        key = (action, tuple(sorted(step["targets"])), query)
        if key in proposed:
            result["repeated_proposals"] += 1
        proposed.add(key)
        if "event" not in step:
            if step.get("operations"):
                raise ValueError("Visual dispatch missing event")
            if step["errors"]:
                result["rejected_tools"] += 1
            continue
        for targets in _dispatches(step, query):
            result["tools"] += 1
            result[action] += 1
            if targets & dispatched:
                result["repeated_tools"] += 1
            dispatched.update(targets)
    return result


def validate(record, case):
    if record["id"] != case["id"] or record["question"] != case["question"]:
        raise ValueError("Question mismatch")
    steps = record["steps"]
    if (not steps or steps[-1]["status"] != record["status"] or
            [s["round"] for s in steps] != list(range(len(steps)))):
        raise ValueError("Incomplete trace")
    counts = count_tools(steps)
    if record["tool_count"] != counts["tools"]:
        raise ValueError("Wrong dispatch count")
    for field in USAGE:
        if record["usage"][field] != sum(s["usage"][field] for s in steps):
            raise ValueError("Wrong usage")
    finish = steps[-1]["termination"] == "finish"
    if finish != bool(record["answer"]) or finish != (record["status"] == "sufficient"):
        raise ValueError("Wrong terminal state")
    if finish and (not record["citations"] or not all(record["citations"].values())):
        raise ValueError("Answer missing citations")
    return counts


def evaluate(case, record, review):
    counts = validate(record, case)
    passed = review["passed"]
    if not isinstance(passed, bool) or not review["note"].strip():
        raise ValueError("Manual adjudication required")
    last = record["steps"][-1]
    cause = last["termination"]
    if passed:
        normal = cause == "finish" and case["expect"] != "absent"
        explicit = cause == "stop" and (case["expect"] == "absent" or
                    (case["expect"] == "conflict" and record["status"] == "conflict"))
        if not (normal or explicit):
            raise ValueError("A guard stop or unsupported answer cannot earn credit")
    row = dict(id=case["id"], group=case["group"], expect=case["expect"],
                passed=passed, note=review["note"], status=record["status"],
                cause=cause, calls=len(record["steps"]), **record["usage"],
                seconds=record["seconds"], model_seconds=record["model_seconds"],
                tool_seconds=record["tool_seconds"], start=record["start"], end=record["end"],
                **{k: counts[k] for k in sorted(TOOLS | {"tools", "repeated_tools", "proposals",
                                                        "repeated_proposals", "rejected_tools"})})
    if "notice" in record:
        row["notice"] = record["notice"]
    return row


def summarize(items):
    times = sorted(r["seconds"] for r in items)
    n = len(items)
    sums = {k: sum(r[k] for r in items) for k in (*USAGE, *sorted(TOOLS), "calls",
            "tools", "repeated_tools", "proposals", "repeated_proposals", "rejected_tools",
            "passed", "seconds", "model_seconds", "tool_seconds")}
    return dict(n=n, **sums, accuracy=sums["passed"]/n, mean_tools=sums["tools"]/n,
                mean_seconds=sums["seconds"]/n, median=median(times), p95=times[ceil(.95*n)-1],
                window_seconds=max(r["end"] for r in items)-min(r["start"] for r in items),
                repeat_rate=sums["repeated_tools"]/sums["tools"] if sums["tools"] else None,
                causes=Counter(r["cause"] for r in items), rounds=Counter(r["tools"] for r in items))


def check_manifest(folder):
    manifest = load(folder/"manifest.json")
    for name in ("cases", "inputs"):
        if digest(folder/(name+".json")) != manifest[name]:
            raise ValueError("Modified " + name)
    cases = load(folder/"cases.json")
    if [c["id"] for c in cases] != list(range(1, 41)) or any(c["group"] not in GROUPS for c in cases):
        raise ValueError("Incomplete or invalid suite")
    return manifest, cases


def template(folder):
    _, cases = check_manifest(folder)
    return {str(c["id"]): dict(sha256=digest(folder/f'q{c["id"]:02}.json'), passed=None,
                               note="") for c in cases}


def score(folder):
    manifest, cases = check_manifest(folder)
    reviews = load(folder/"reviews.json")
    items = []
    for case in cases:
        i = case["id"]
        path = folder/f"q{i:02}.json"
        review = reviews[str(i)]
        if digest(path) != review["sha256"]:
            raise ValueError(f"Trace {i} changed, review it again")
        record = load(path)
        if record["model"] != manifest["model"]:
            raise ValueError("Unexpected model")
        items.append(evaluate(case, record, review))
    groups = {g:summarize([r for r in items if r["group"] == g]) for g in GROUPS}
    return dict(model=manifest["model"], all=summarize(items), groups=groups, items=items)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--template", action="store_true")
    cli.add_argument("--template-file", type=Path)
    args = cli.parse_args()
    data = template(args.folder) if args.template or args.template_file else score(args.folder)
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if args.template_file:
        with args.template_file.open("x", encoding="utf8") as output:
            output.write(text)
    else:
        print(text)
