"""Verify quantitative visual answers against the text actually sent with the crop."""
import re
from decimal import Decimal
from claim_checks import supported


def table_difference(text):
    """Compute only the unambiguous two-arm, single-measurement case in the crop."""
    rows = []
    for line in text.splitlines():
        fields = [v.strip() for v in line.strip(" |").split("|")]
        if len(fields) != 2 or not re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", fields[-1]):
            continue
        rows.append(fields)
    if len(rows) != 2:
        return ""
    controls = [v for k, v in rows if re.fullmatch("baseline|control|对照组?|基线", k, re.I)]
    methods = [v for k, v in rows if re.fullmatch("ours|proposed|treatment|实验组|本方法|本文", k, re.I)]
    if len(controls) != 1 or len(methods) != 1:
        return ""
    baseline, method = controls[0], methods[0]
    if baseline.endswith("%") != method.endswith("%") or max(len(method), len(baseline)) > 30:
        return ""
    diff = Decimal(method.rstrip("%")) - Decimal(baseline.rstrip("%"))
    unit = "个百分点" if method.endswith("%") or re.search(r"[|].*[%％]", text.splitlines()[0]) else "（原表单位）"
    return f"按选区复算，实验组减去基线为 {method} − {baseline} = {diff:f} {unit}。"


def checked_answer(answer, source, cited, kind):
    # Formula numbers, subscripts and dimensions are not tabular measurements.
    sources = {s["citation_number"]: s["excerpt"] for s in [source, *cited]}
    selected = source["excerpt"]
    difference = table_difference(selected) if kind == "table" else ""
    link = re.compile(r"\[(\d+)\]\(#evidence-\d+\)")
    output, rejected = [], False
    for line in answer.splitlines():
        body = link.sub("", line)
        indices = [int(n) for n in link.findall(line)] or [1]
        facts = [sources[n] for n in indices if n in sources]
        quantitative = (re.search(r"\d\s*(?:%|％|个百分点|分贝|毫秒|秒|kg|km|ms|mg|cm)|\d+\.\d+", body)
                        or (kind == "table" and re.search(r"\d", body)))
        if quantitative:
            if difference and 1 in indices:
                facts.append(difference)
            # Flattened table values may lack units and cells may have shifted.
            # In that case prefer a raw local computation to a speculative restatement.
            if not supported(body, facts) or _swapped_rows(body, selected):
                rejected = True
                continue
        output.append(line)
    if rejected:
        output.append((difference or "部分读数或比较无法与所引内容核对，请查看选区原文。") + " [1](#evidence-1)")
    return "\n".join(output).strip(), rejected


def _swapped_rows(body, selected):
    for label, aliases in (("baseline", r"baseline|基线"), ("ours", r"ours|本文|本方法")):
        cell = re.search(r"(?im)^\s*\|?\s*" + label + r"\s*\|\s*([-+]?\d+(?:\.\d+)?)%?\s*\|?\s*$", selected)
        if not cell:
            continue
        for m in re.finditer(r"(?:" + aliases + r")\s*(?:为|是|达到|is|=|:|：)\s*([-+]?\d+(?:\.\d+)?)", body, re.I):
            if Decimal(m[1]) != Decimal(cell[1]):
                return True
    return False
