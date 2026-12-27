"""Local text equivalents for visual regions. The original PDF crop remains authoritative."""
from collections import Counter
from itertools import groupby
from statistics import median
import re


def _formula(chars):
    """Read a single baseline with scripts. Do not guess fractions or multiline displays."""
    if not chars or len(chars) > 500 or any(not c["upright"] for c in chars):
        return None
    chars = sorted(chars, key=lambda c: c["x0"])
    size = max(round(c["size"], 1) for c in chars)
    base = [c for c in chars if c["size"] >= size * .86]
    if not base or size <= 0:
        return None
    center = lambda c: (c["top"] + c["bottom"]) / 2
    mid = median(map(center, base))
    if any(abs(center(c)-mid) > .3*size for c in base):
        return None
    out = []
    for is_base, group in groupby(chars, key=lambda c: c["size"] >= size * .86):
        items = list(group)
        if is_base:
            out.extend(c["text"] for c in items)
            continue
        if not out or any(abs(center(c)-mid) < .10*size for c in items):
            return None
        for op, part in (("_", [c for c in items if center(c) > mid]),
                         ("^", [c for c in items if center(c) < mid])):
            if part:
                value = "".join(c["text"] for c in part)
                if not re.fullmatch(r"[\w+=−\-.,]+", value):
                    return None
                # A second script level, for example the i in e_{c_i}.
                smaller = next((j for j, c in enumerate(part) if c["size"] < part[0]["size"]*.86), None)
                if smaller and all(c["size"] < part[0]["size"]*.86 for c in part[smaller:]):
                    nested = "_" if center(part[smaller]) > center(part[0]) else "^"
                    value = ("".join(c["text"] for c in part[:smaller]) + nested +
                             "{" + "".join(c["text"] for c in part[smaller:]) + "}")
                out.append(op + "{" + value + "}")
    return "".join(out)


def _cell_text(cell):
    return (cell or "").strip().replace("\n", " ").replace("|", r"\|")


def _markdown(rows):
    columns = len(rows[0])
    rows = ["| " + " | ".join(map(_cell_text, row)) + " |" for row in rows]
    rows.insert(1, "| " + " | ".join(["---"] * columns) + " |")
    return "\n".join(rows)


def _table(region):
    # PDF text order can split even one row across two columns. Rejoin by baseline.
    if len(region.edges) <= 1500:
        tables = [t for t in region.find_tables() if len(t.rows) > 1 and len(t.rows[0].cells) > 1]
        if len(tables) == 1:
            table = tables[0]
            rows = table.extract()
            if any(any(r) for r in rows):
                x0, y0, x1, y1 = table.bbox
                outside = region.filter(lambda c: c["object_type"] != "char" or not (
                    x0 <= (c["x0"] + c["x1"])/2 <= x1 and y0 <= (c["top"] + c["bottom"])/2 <= y1))
                return "markdown", (outside.extract_text() + "\n" + _markdown(rows)).strip()
    words = region.extract_words(x_tolerance=1.5, y_tolerance=2, return_chars=True)
    lines = []
    for w in sorted(words, key=lambda w: w["top"]):
        if not lines or w["top"] - lines[-1][0]["top"] > 2:
            lines.append([])
        lines[-1].append(w)
    cells, colors = [], []
    for line in lines:
        row, last = [], None
        for w in sorted(line, key=lambda w: w["x0"]):
            if last is None or w["x0"]-last > .68*(w["bottom"]-w["top"]):
                row.append(w["text"])
            else:
                row[-1] += " " + w["text"]
            last = w["x1"]
        cells.append(row)
        inks = Counter(str(c.get("non_stroking_color")) for w in line for c in w["chars"])
        color, count = inks.most_common(1)[0]
        colors.append({"(0.0, 0.0, 1.0)": "蓝色", "(1.0, 0.0, 0.0)": "红色"}.get(color, "")
                      if count == sum(inks.values()) else "")
    # Only invent column boundaries for a consistent header and at least two data rows.
    first = next((i for i, row in enumerate(cells) if len(row) > 1), len(cells))
    body = cells[first:]
    if len(body) >= 3 and len(set(map(len, body))) == 1:
        if any(colors[first+1:]):
            body = [row+[color] for row, color in zip(body, ["行颜色", *colors[first+1:]])]
        return "markdown", "\n".join([*(" ".join(r) for r in cells[:first]), _markdown(body)])
    return "layout", region.extract_text(layout=True).strip()


def material(page, hit):
    left, top = page.bbox[:2]
    box = tuple(origin + p*size for p, origin, size in
                zip(hit["rect"], (left, top)*2, (page.width, page.height)*2))
    region = page.crop(box, strict=False)
    if hit["kind"] == "table":
        return _table(region)
    if hit["kind"] == "formula":
        formula = _formula([c for c in region.chars if c["text"].strip()])
        if formula:
            return "math_text", formula
        return "layout", region.extract_text(layout=True).strip()
    return "figure_text", region.extract_text().strip()
