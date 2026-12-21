"""Conservative first-page bibliography recovery for PDFs with empty document info."""
import re
from statistics import median

import pdfplumber


STOP = re.compile(r"^(?:abstract\b|摘要|摘\s*要|keywords?\b|index terms\b|(?:1\.?\s+)?introduction\b)", re.I)
AFFILIATION = re.compile(
    r"@|https?://|www\.|\b(?:university|institute|department|college|laborator\w*|labs?|school|"
    r"faculty|academy|centre|center|research|technology|sciences?|engineering|hospital|"
    r"anonymous|authors?|submitted|proceedings|conference|abstract|keywords?|preprint|"
    r"corresponding|accepted|received|available|review|journal|transactions)\b|"
    r"大学|学院|实验室|研究所|研究院|通讯作者|匿名|医院|公司|摘要|关键词", re.I)
YEAR = r"((?:19|20)\d{2})(?!\d)"
PUBLICATION = [
    re.compile(r"(?:published(?: online)?|available online|date of publication|出版日期|出版时间)"
               r"[\s:：,\w.-]{0,30}?" + YEAR, re.I),
    re.compile(r"\b\d{1,4}\s*\(" + YEAR + r"\)\s*(?:\d+|[A-Z]\d+)", re.I),
    re.compile(r"(?:proceedings of|findings of|conference on|transactions on|journal of|"
               r"\bvol\.?\s*\d+|第\s*\d+\s*卷).{0,115}?" + YEAR, re.I),
    re.compile(r"(?:©|copyright(?:\s*\(c\))?)\s*" + YEAR, re.I),
]


def publication_year(lines, height):
    # Ignore inline citations, reference lists and PDF creation/modification dates.
    margins = []
    for line in lines:
        if re.fullmatch(r"(?:\d+\.?\s*)?(references|bibliography|参考文献)", line["text"].strip(), re.I):
            break
        if line["top"] < height * .23 or line["top"] > height * .78:
            margins.append(line["text"])
    for pattern in PUBLICATION:
        years = {int(m.group(1)) for text in margins if (m := pattern.search(text))}
        if len(years) == 1:
            return years.pop()
    return None


def _names(line):
    # Split separate author columns before removing affiliation superscripts.
    chunks = [""]
    right = None
    for c in line["chars"]:
        if c["size"] < line["size"] * .82:
            continue
        if right is not None and c["x0"] - right > line["size"] * 1.5:
            chunks.append("")
        elif right is not None and c["x0"] - right > 1:
            chunks[-1] += " "
        chunks[-1] += c["text"]
        right = c["x1"]
    people = []
    for chunk in chunks:
        if AFFILIATION.search(chunk):
            continue
        for token in re.split(r"[,;，、；&]|\band\b|(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff]{2,4}\b)", chunk):
            name = re.sub(r"[\d*⁎∗†‡§✉¹²³⁴⁵⁶⁷⁸⁹]+", "", token).strip(" ,· ")
            name = " ".join(name.split())
            if re.fullmatch(r"[\u3400-\u9fff]{2,4}", name):
                people.append(name)
                continue
            parts = name.split()
            if 2 <= len(parts) <= 5 and all(
                (p[0].isupper() or p in ("de", "van", "von", "da", "del", "der", "di"))
                and re.fullmatch(r"[^\W\d_][^\W\d_.'’\-]*(?:[.'’\-][^\W\d_]*)*", p)
                for p in parts
            ):
                people.append(name)
    return people


def front_matter(path, title=""):
    with pdfplumber.open(path, pages=[1]) as pdf:
        page = pdf.pages[0]
        height = page.height
        lines = page.extract_text_lines(x_tolerance=1)
    result = {}
    year = publication_year(lines, height)
    if year:
        result["year"] = year
        for row in lines:
            venue = re.match(r"((?:Findings of|Proceedings of) .{6,180}?)\s*,\s*(?:pp\.|pages)\s*\d", row["text"], re.I)
            if venue and str(year) in venue[1]:
                result["venue"] = venue[1]
                break
    header = []
    for line in lines:
        if line["top"] > height * .5 or STOP.match(line["text"]):
            break
        line["size"] = median(c["size"] for c in line["chars"])
        header.append(line)
    candidates = [i for i, line in enumerate(header)
                  if line["top"] < height * .32 and len(line["text"]) >= 5 and line["size"] >= 11
                  and not re.search(r"@|https?://|^arXiv:|^doi:", line["text"], re.I)]
    if not candidates:
        return result

    def canonical(text):
        return re.sub(r"\W+", "", text.casefold())

    first = max(candidates, key=lambda i: (
        bool(title and canonical(title).startswith(canonical(header[i]["text"]))),
        round(header[i]["size"], 1)))
    end = first + 1
    while end < min(len(header), first + 5):
        prev, row = header[end - 1], header[end]
        if (abs(row["size"] - header[first]["size"]) > .65
                or row["top"] - prev["bottom"] > row["size"] * .6):
            break
        end += 1
    headline = " ".join(line["text"] for line in header[first:end])
    if len(canonical(title)) >= 6 and not canonical(headline).startswith(canonical(title)):
        return result
    people = []
    size = None
    for row in header[end:end + 16]:
        if row["top"] - header[end - 1]["bottom"] > (175 if people else 55):
            break
        if size and abs(size - row["size"]) > .65:
            continue
        names = _names(row)
        if names:
            size = row["size"]
            people.extend(names)
        elif not people and AFFILIATION.search(row["text"]):
            break
    if 6 <= len(headline) <= 450 and (people or any(STOP.match(row["text"]) for row in lines[:22])):
        result["title"] = headline
    if people and "title" in result:
        result["authors"] = list(dict.fromkeys(people))[:60]
    return result
