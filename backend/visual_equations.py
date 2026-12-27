"""Locate displayed math in normalized PDF coordinates, including detached tags."""
import re
from statistics import median

from visual_bounds import union

_TAG = re.compile(r"(?:^|\s)([（(]\s*(?:[A-Z]\.)?\d{1,3}(?:[.-]\d+)*[a-z]?\s*[)）])\s*$", re.I)
_RELATION = re.compile(r"[=≈≠≡∝≤≥≔∼∈∉⊆⊂⇔⇒←→<>]")
_MATH = re.compile(r"[∫∑∏∇±∂√∞∪∩∨∧⊕⊗×÷∝∼∈≤≥≈≠⇒⇔]")
_ALGORITHM = re.compile(r"^(?:algorithm|procedure|算法)\s*(?:[A-Z]?\d+|[IVXLCDM]+)\b", re.I)
_CODE = re.compile(
    r"^(?:\d+\s*[:：]|(?:input|output|require|ensure|return|输入|输出)\s*[:：]|[•▷⊲])"
    r"|(?:https?://|[?&]\w+=|::=|\\n|[a-z]\w*\.\w+\(|(?:^|\s)[a-z]\w{2,}_\w{2,}\s*=)", re.I,
)


def _algorithm_boxes(lines, rules, em):
    # LaTeX algorithm/algorithmic blocks normally have a rule above their
    # heading and another at the end. Match the same column and rule width.
    for text, (x, top, right, bottom) in lines:
        if not _ALGORITHM.match(text):
            continue
        for left, y, end in rules:
            if not (-.35*em <= top-y < em and abs(x-left) < .035 and end >= right-.01):
                continue
            ends = [t for a, t, b in rules if abs(a-left) < .01 and abs(b-end) < .01
                    and t > bottom + 1.5*em]
            if ends:
                yield left, y, end, min(ends)
                break


def _inside(box, regions):
    x, y, r, b = box
    return any(l <= (x+r)/2 <= right and top <= (y+b)/2 <= bottom
               for l, top, right, bottom in regions)


def _fragment(text):
    """Accept small components of a formula, even a lone index or number."""
    if not text or len(text) > 260 or _CODE.search(text):
        return False
    value = re.sub(r"\(cid:\d+\)", "", text)
    # Worded numerators ("#matched labels") and conditions inside a
    # cases environment are included only alongside a mathematical row.
    if len(value) < 65 and re.match(r"^(?:#\w|.{1,22},\s*(?:if\b|otherwise\b|当|若))", value, re.I):
        return True
    if re.search(r"[\u4e00-\u9fff]{4}|\b(?:where|which|then|with|the|by|from|into|only|we|our|as|was|is|are|in)\b",
                 value, re.I):
        return False
    if re.search(r"^\d+\s*=\s*[a-z]{3,}\b|^\([a-z]{3,}\s|\b(?:e\.g\.|i\.e\.)", value, re.I):
        return False
    words = re.findall(r"[A-Za-z]{3,}", value)
    starts_like_prose = re.match(r"^(?:[a-z]{3,}:|[a-z]{4,}\s+[a-z]{3,}\b)", value, re.I)
    if not _TAG.search(value) and (len(words) > 4 or starts_like_prose):
        return False
    if len(words) >= 2 and not (_RELATION.search(value) or _MATH.search(value) or re.search(r"[+−*/]", value)):
        return False
    return True


def _formula_line(text):
    # An operator alone, a loop assignment, or an isolated lower index is
    # insufficient. Evaluate the complete band, not just the line with '='.
    if not _fragment(text):
        return False
    tag = _TAG.search(text)
    body = text[:tag.start()] if tag else text
    if len(re.findall(r"\w", body)) < 2:
        return False
    return bool(_RELATION.search(body) or _MATH.search(body)
                or (tag and re.search(r"[+\-−*/^]|\w+\s*\(", body)))


def _columns(lines):
    """Use repeated text margins to distinguish a true gutter from a fraction."""
    prose = [box for text, box in lines if len(text) >= 32 and box[2]-box[0] > .25]
    left = [b for b in prose if b[2] <= .51]
    right = [b for b in prose if b[0] >= .49]
    full = [b for b in prose if b[0] < .4 and b[2] > .6]
    if min(len(left), len(right)) >= 3 and len(full) < min(len(left), len(right)):
        return (median(b[2] for b in left) + median(b[0] for b in right))/2
    return None


def _split_tags(group):
    # Separate neighbouring numbered equations, even if their indices touch.
    tags = [(b[1]+b[3])/2 for text, b in group if _TAG.search(text)]
    if len(tags) < 2:
        yield group
        return
    parts = [[] for _ in tags]
    for row in group:
        y = (row[1][1]+row[1][3])/2
        parts[min(range(len(tags)), key=lambda i: abs(tags[i]-y))].append(row)
    yield from (part for part in parts if part)


def _separate_on_same_line(previous, text, box, em):
    # Two independent formulas can sit on opposite sides of a gutter. Keep
    # a continuation after an open delimiter attached to its left half.
    prefix, left = previous
    return (abs(left[1]-box[1]) <= .3*em and box[0]-left[2] > .025
            and _RELATION.search(prefix) and _RELATION.search(text)
            and _formula_line(prefix) and _formula_line(text)
            and all(prefix.count(a) <= prefix.count(b) for a, b in ("()", "[]", "{}")))


def _bands(rows, em):
    group, last = [], 0.
    prose_bottom = 0.
    for text, box in rows:
        if not _fragment(text):
            prose_bottom = max(prose_bottom, box[3])
            if group:
                yield from _split_tags(group)
                group = []
            continue
        # Subscripts extracted as separate lines still belong to the preceding
        # prose when they overlap it. Do not pull them into the next display.
        if not group and box[1] < prose_bottom and box[3] < prose_bottom + .35*em:
            continue
        if group and (box[1]-last > .58*em or _separate_on_same_line(group[-1], text, box, em)):
            yield from _split_tags(group)
            group = []
        last = max(box[3], last) if group else box[3]
        group.append((text, box))
    if group:
        yield from _split_tags(group)


def _display(group, rows, em, center, gutter):
    bounds = group[0][1]
    tag, parts = "", []
    for text, rect in group:
        bounds = union(bounds, rect)
        match = _TAG.search(text)
        if match:
            tag = match[1]
            text = text[:match.start()]
        if text:
            parts.append(text)
    if not parts:
        return
    if not any(map(_formula_line, parts)) and not _formula_line(" ".join(parts) + " " + tag):
        return
    x, top, r, bottom = bounds
    if not tag:
        if abs((x+r)/2 - center) > (.09 if gutter else .13):
            return
        if not any(_RELATION.search(t) or _MATH.search(t) for t in parts):
            return
    # Do not include a line of surrounding prose or a neighbouring equation.
    before = max((b[3] for _, b in rows if b[3] <= top and b[0] < r and b[2] > x), default=0.)
    after = min((b[1] for _, b in rows if b[1] >= bottom and b[0] < r and b[2] > x), default=1.)
    if not tag and (min(top-before, after-bottom) < .06*em or max(top-before, after-bottom) < .27*em):
        return
    box = (max(0., x-.008), max((before+top)/2, top-.36*em),
           min(1., r+.008), min((after+bottom)/2, bottom+.4*em))
    label = " ".join(parts)[:460].strip()
    if tag:
        label += " " + tag
    return "formula", label, tuple(round(v, 6) for v in box), True


def equation_regions(lines, visual_boxes, rules):
    """Lines must be sorted by top. Return only standalone math regions."""
    heights = [b[3]-b[1] for text, b in lines if len(text) > 15 and .005 < b[3]-b[1] < .035]
    em = median(heights) if heights else .013
    excluded = [*visual_boxes, *_algorithm_boxes(lines, rules, em)]
    gutter = _columns(lines)
    columns = [[], []] if gutter else [[]]
    for text, box in lines:
        if _inside(box, excluded):
            continue
        side = int(gutter is not None and box[0] >= gutter)
        columns[side].append((text, box))
    for side, rows in enumerate(columns):
        center = (.72 if side else .28) if gutter else .5
        for group in _bands(rows, em):
            hit = _display(group, rows, em, center, gutter)
            if hit:
                yield hit
