"""Same 84 v3 questions and the same grading rules. Only --send requests new responses."""
import re
from collections import Counter

from benchmark_t3_v3 import main
from t3_tool_cases import CASES
import t3_assessment_v3 as v3
import t3_assessment_v4 as v4


def search_checks(report, column):
    """Separate keyword matches, actual rewrites, and precise section choices.
    A full-scope query can pass the legacy rubric without hitting a section."""
    stats = Counter()
    for case, row in zip(CASES, report["tools"]["rows"], strict=True):
        assert row["id"] == case["id"]
        result = row[column]
        if case["action"] != "search_evidence":
            stats["raw_extra_search"] += int(result["response"].get("action") == "search_evidence")
            stats["final_extra_search"] += int((result["resolved"] or {}).get("action") == "search_evidence")
            continue
        stats["expected"] += 1
        if not result["tool"]:
            continue
        stats["chose_search"] += 1
        raw = result["response"]
        resolved = result["resolved"] or {}
        for name, output in (("raw", raw), ("final", resolved)):
            query = output.get("query")
            if not isinstance(query, str) or not query.strip():
                continue
            stats[name+"_nonempty"] += 1
            if all(re.search(pattern, query, re.I) for pattern in case["terms"]):
                stats[name+"_query_concepts"] += 1
        if result.get("raw_tool",result["tool"]) and result.get("raw_target",result["target"]):
            stats["raw_rubric_hit"] += 1
        if resolved.get("targets"):
            stats["hard"] += 1
            stats["hard_and_target"] += int(result["target"] and result["valid"])
        elif result["section_hint"]:
            stats["model_soft" if raw.get("prefer_section") else "program_soft"] += 1
            stats["soft_exact"] += int(result["section_hint"]["title"] == row["destination"])
    return dict(stats)


if __name__ == "__main__":
    report = main(previous=v3, version=v4, suffixes=("v3","v4"),
                  base_dir="t3-2a-v3", out_dir="t3-2a-v4")
    if report:
        for column in ("before","after"):
            print(column, search_checks(report, column))
