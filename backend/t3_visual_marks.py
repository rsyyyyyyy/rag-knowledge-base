"""Match small repeated PDF image symbols to nearby text inside a table."""
from collections import Counter
from io import BytesIO

import pdfplumber
from PIL import Image


def _stacks(region):
    """Group abutting vector rectangles by x without guessing axis or category names."""
    columns = {}
    for r in region.rects:
        rgb = r.get("non_stroking_color")
        if (not r.get("fill") or not isinstance(rgb, (tuple,list)) or len(rgb) != 3
                or max(rgb)-min(rgb) < .08 or r["width"] < 2 or r["height"] < .2):
            continue
        color = "#%02x%02x%02x" % tuple(round(max(0,min(1,c))*255) for c in rgb)
        key = round(r["x0"],1),round(r["x1"],1)
        columns.setdefault(key,[]).append((r["top"],r["bottom"],color))
    stacks = []
    for (x, right), parts in sorted(columns.items()):
        parts.sort(reverse=True)
        if (len(parts) < 2 or len({p[2] for p in parts}) < 2
                or any(abs(a[0]-b[1]) > .3 for a,b in zip(parts,parts[1:]))):
            continue
        stacks.append([round((x+right)/2,1),*[p[2] for p in parts]])
    return stacks if 2 <= len(stacks) <= 32 else []


def geometry(path, page_index, box, kind):
    """Bounded geometric hints for digital PDFs. Omit noisy, oversized and scanned layouts."""
    with pdfplumber.open(path, pages=[page_index + 1]) as pdf:
        page = pdf.pages[0]
        if page.cropbox and page.cropbox != page.mediabox:
            return {}
        x,y = page.bbox[:2]
        left,top,right,bottom = box
        region = page.within_bbox((x+left*page.width,y+top*page.height,
                                  x+right*page.width,y+bottom*page.height))
        if kind == "figure":
            stacks = _stacks(region)
            return {"stack_colors":stacks} if stacks else {}
        words = region.extract_words()
        if kind == "table" and 2 <= len(words) <= 90:
            return {"word_centers":[[w["text"][:60], round((w["x0"]+w["x1"])/2),
                                     round(w["top"])] for w in words]}
        return {}


def _fill(crop, bounds, mark):
    """Only describe a fill when both the rim and the center are unambiguous."""
    x0, y0, x1, y1 = bounds
    sx, sy = crop.width / (x1 - x0), crop.height / (y1 - y0)
    region = crop.crop(((mark["x0"] - x0) * sx, (mark["top"] - y0) * sy,
                        (mark["x1"] - x0) * sx, (mark["bottom"] - y0) * sy))
    if min(region.size) < 10:
        return ""
    pixels = region.resize((7, 7), Image.Resampling.BOX).load()
    rim = [pixels[i, j] for i in (0, 6) for j in (2, 3, 4)]
    rim.extend(pixels[j, i] for i in (0, 6) for j in (2, 3, 4))
    center = [pixels[i, j] for i in (2, 3, 4) for j in (2, 3, 4)]
    if max(rim) < 160:
        if min(center) > 215:
            return "空心"
        if max(center) < 125:
            return "实心"
    return ""


def table_marks(path, page_index, box, jpeg) -> list[dict]:
    """Labels in page order. A shared symbol means the exact same PDF image XObject.

    Scanned tables and marks drawn as paths have no such identity. In that
    case leave interpretation to the original crop instead of guessing.
    """
    with pdfplumber.open(path, pages=[page_index + 1]) as pdf:
        page = pdf.pages[0]
        if page.cropbox and page.cropbox != page.mediabox:
            return []
        left, top, right, bottom = box
        x, y = page.bbox[:2]
        bounds = (x + left * page.width, y + top * page.height,
                  x + right * page.width, y + bottom * page.height)
        region = page.within_bbox(bounds)
        marks = [m for m in region.images
                 if m["stream"].objid is not None
                 and 3 <= min(m["width"], m["height"])
                 and max(m["width"], m["height"]) <= 24
                 and 0.6 <= m["width"] / m["height"] <= 1.6]
        counts = Counter(m["stream"].objid for m in marks)
        repeated = [m for m in marks if counts[m["stream"].objid] > 1]
        # Never silently truncate the order of a large group of icons.
        if not repeated or len(repeated) > 48:
            return []
        words = region.extract_words(x_tolerance=2)
        with Image.open(BytesIO(jpeg)) as image:
            crop = image.convert("L")
        symbols, result = {}, []
        for mark in sorted(repeated, key=lambda m: (m["top"], m["x0"])):
            mid = (mark["top"] + mark["bottom"]) / 2
            adjacent = min((w for w in words if w["top"] <= mid <= w["bottom"]
                            and 0 <= w["x0"] - mark["x1"] <= mark["height"]),
                           key=lambda w: w["x0"], default=None)
            symbol = symbols.setdefault(mark["stream"].objid, f"M{len(symbols) + 1}")
            result.append(dict(symbol=symbol, fill=_fill(crop, bounds, mark),
                               right=adjacent["text"][:64] if adjacent else ""))
        return result
