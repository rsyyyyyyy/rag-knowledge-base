"""Caption and artwork bounds in the normalized, visible PDF page."""
import re
from itertools import groupby

import pypdfium2 as pdfium

from pdf_text import PDFIUM_LOCK


def page_ink(path, index, aspect):
    # Use the same renderer and crop box as visual Q&A. Only a small binary
    # mask survives rendering, and only for this page. No OCR or model calls.
    with PDFIUM_LOCK, pdfium.PdfDocument(path) as doc:
        page = doc[index]
        try:
            w, h = page.get_size()
            if abs(w / h - aspect) > .01:
                return None
            bitmap = page.render(scale=min(2, 1280 / max(w, h)), grayscale=True)
            try:
                return bitmap.to_pil().convert("L").point(lambda pixel: 255 if pixel < 235 else 0)
            finally:
                bitmap.close()
        finally:
            page.close()


def union(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _lane(box, captions, lines):
    """Keep a neighbouring column or a second chart out of the projection."""
    x, top, right, bottom = box
    left, end = 0., 1.
    if right <= .51 and (x + right) / 2 < .4:
        end = max(.5, right)
    elif x >= .49 and (x + right) / 2 > .6:
        left = min(.49, x)
    # Columns may have different widths. Look for an actual gutter, including
    # the case of text flowing around a single float.
    for _, other in lines:
        if other[3] < top or other[1] > bottom or other[2] - other[0] < .12:
            continue
        if other[2] < x and x - other[2] < .12:
            left = (other[2] + x) / 2
        elif other[0] > right and other[0] - right < .12:
            end = (right + other[0]) / 2
    for _, _, other in captions:
        if abs(top - other[1]) > bottom - top:
            continue
        if other[2] < x:
            left = max(left, (other[2] + x) / 2)
        elif other[0] > right:
            end = min(end, (right + other[0]) / 2)
    return left, end


def _caption(label, first, lines, captions, rules):
    """Follow aligned lines of matching type size, stopping before body or grid."""
    height = first[3] - first[1]
    width = first[2] - first[0]
    cap = first
    starts = {box for _, _, box in captions}
    for text, line in lines:
        gap = line[1] - cap[3]
        if gap > .55 * height:
            break
        if gap < -.25 * height or line[2] <= first[0] or line[0] >= first[2]:
            continue
        if (line in starts or not .78 * height <= line[3]-line[1] <= 1.17 * height
                or line[2]-line[0] > width * 1.24
                or re.match(r"^(?:\d+(?:\.\d+)*\s+[A-Z]|[A-Z]\.\s+[A-Z])", text)):
            break
        aligned = abs(line[0] - first[0]) < .035 or abs(line[0]+line[2]-first[0]-first[2]) < .06
        if not aligned or any(cap[3]-.002 <= y <= line[1]+.002 and l < line[2] and r > line[0]
                              for l, y, r in rules):
            break
        label = label.rstrip("-") + ("" if label.endswith("-") else " ") + text
        cap = union(cap, line)
        if line[2] - line[0] < .8 * width:
            break
    return label[:480], cap


def _table_rules(cap, rules, lane, upper, lower, height):
    """Match the outer rules of a grid or a booktabs table on either side."""
    candidates = [(x, y, r) for x, y, r in rules
                  if upper < y < lower and x >= lane[0]-.015 and r <= lane[1]+.015
                  and x < cap[2] and r > cap[0]]
    matches = []
    for above in (False, True):
        edge = cap[1] if above else cap[3]
        side = [(edge-y if above else y-edge, x, r) for x, y, r in candidates]
        side = sorted((d, x, r) for d, x, r in side if d >= -.25*height)
        for distance, left, right in side:
            if distance > 2.8 * height:
                break
            # Ignore a short header divider or a page-wide running header.
            aligned = [d for d, x, r in side if abs(x-left) < .012 and abs(r-right) < .012]
            far = max(aligned)
            if far - distance < 1.4 * height:
                continue
            top, bottom = (edge-far, edge-distance) if above else (edge+distance, edge+far)
            # A caption between two tables normally spans a similar width to its own table.
            score = distance + .05 * abs((cap[2]-cap[0]) - (right-left))
            matches.append((score, (left, top, right, bottom)))
            break
    return min(matches)[1] if matches else None

def _ink_block(ink, lane, start, limit, height, above):
    """Walk from the caption towards the object until a layout gap, in ems."""
    if ink is None:
        return None
    w, h = ink.size
    left, right = (round(x*w) for x in lane)
    top, bottom = sorted((round(start*h), round(limit*h)))
    if bottom <= top or right <= left:
        return None
    strip = ink.crop((left, top, right, bottom))
    rows = strip.getprojection()[1]
    if above:
        rows.reverse()
    # Ignore trailing antialiasing from the caption at the start of the strip.
    pos = last = 0
    em = max(4, height*h)
    for filled, run in groupby(rows):
        size = sum(1 for _ in run)
        if not filled and size > (3.8 if last < .5*em else 1.08) * em:
            break
        pos += size
        if filled:
            last = pos
    if last < 1.5*em:
        return None
    y0, y1 = (bottom-last, bottom) if above else (top, top+last)
    bounds = ink.crop((left, y0, right, y1)).getbbox()
    if bounds:
        x, y, r, b = bounds
        return (left+x)/w, (y0+y)/h, (left+r)/w, (y0+b)/h


def _padded(box, lane, ink, height):
    x, top, right, bottom = box
    pad = min(.009, height * .65)
    up = down = pad
    if ink is not None:
        w, h = ink.size
        # PDF character boxes may stop above descenders or a subscript. Follow
        # ink connected to the last row, but only into the next half-em and
        # only if a blank row separates it from the next paragraph.
        row = max(0, int(bottom*h)-1)
        end = min(h, round((bottom + .5*height)*h))
        if end > row:
            rows = ink.crop((int(x*w), row, round(right*w), end)).getprojection()[1]
            if 0 in rows:
                bottom = max(bottom, (row + rows.index(0))/h)
        # Leave a small margin without bleeding into the next paragraph.
        for above in (True, False):
            # A rule is located at the centre of its stroke. Ignore its outer
            # antialiased pixels when looking for the next line of text.
            fringe = min(.002, pad / 3)
            start, end = (top-2*pad, top-fringe) if above else (bottom+fringe, bottom+2*pad)
            mask = ink.crop((int(x*w), round(start*h), round(right*w), round(end*h)))
            bounds = mask.getbbox()
            if bounds:
                if above:
                    up = min(up, max(.001, ((mask.height-bounds[3])/h + fringe)/2))
                else:
                    down = min(down, max(.001, (bounds[1]/h + fringe)/2))
    return max(lane[0], x-.007), max(0., top-up), min(lane[1], right+.007), min(1., bottom+down)


def locate(caption, captions, lines, rules, objects, ink):
    kind, label, first = caption
    height = first[3] - first[1]
    lane = _lane(first, captions, lines)
    label, cap = _caption(label, first, lines, captions, rules)
    # Never walk past another caption in the same column.
    adjacent = [b for _, _, b in captions if b[0] < lane[1] and b[2] > lane[0]]
    upper = max((b[3] for b in adjacent if b[3] < cap[1]), default=0.)
    lower = min((b[1] for b in adjacent if b[1] > cap[3]), default=1.)
    # An aligned outer border is more reliable than PDF text in adjacent columns.
    body = _table_rules(cap, rules, lane, upper, lower, height) if kind == "table" else None
    # A line of prose crossing the local gutter marks where the full-width
    # paragraph resumes. Small gaps there are insufficient as a delimiter.
    for text, line in lines:
        if body is not None:
            break
        if len(text) < 35 or line[3]-line[1] < .9 * height:
            continue
        if any(abs(boundary-.5) > .02 and line[0]+.012 < boundary < line[2]-.012
               for boundary in lane):
            if line[3] < cap[1]:
                upper = max(upper, line[3])
            elif line[1] > cap[3]:
                lower = min(lower, line[1])

    above = kind == "figure" or (body is not None and body[3] <= cap[1]+.25*height)
    start = cap[1] if above else cap[3]
    if body is None:
        body = _ink_block(ink, lane, start, upper if above else lower, height, above)
    elif not above:
        for text, line in lines:
            if (-.1*height <= line[1]-body[3] < .5*height
                    and lane[0] <= line[0] < line[2] <= lane[1]
                    and re.match(r"^(?:[*†‡]|Notes?[:.]|注[:：])", text, re.I)):
                body = union(body, line)

    measured = False
    for other, rect in objects:
        if other != kind or rect[0] < lane[0]-.01 or rect[2] > lane[1]+.01:
            continue
        if min(cap[2], rect[2]) <= max(cap[0], rect[0]):
            continue
        distance = start - rect[3] if above else rect[1] - start
        if not -height <= distance <= 3.2 * height:
            continue
        if body is None or (rect[1] <= body[1]+height and rect[3] >= body[3]-height):
            measured = True
            body = rect if body is None else union(body, rect)

    box = union(cap, body) if body else cap
    # Preserve exact grid coordinates including the outer border.
    if not (measured and kind == "table"):
        x, top, right, bottom = _padded(box, lane, ink, height)
        if upper and upper < box[1]:
            top = max(top, (upper + box[1]) / 2)
        if lower < 1 and lower > box[3]:
            bottom = min(bottom, (lower + box[3]) / 2)
        box = x, top, right, bottom
    return kind, label, tuple(round(v, 6) for v in box), not measured
