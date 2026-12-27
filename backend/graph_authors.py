"""Read author roles from the indexed byline and explicit first-page notes."""
import re
import unicodedata
from collections import defaultdict


ROLE_LABELS = {"first": "第一作者", "co_first": "共同第一作者", "corresponding": "通讯作者"}
_CORRESPONDING = r"(?:correspondingauthors?|correspondence(?:shouldbeaddressed)?to|通讯作者|通信作者)"
_EQUAL = (r"(?:co-?firstauthors?|jointfirstauthors?|(?:have)?contribut(?:ed|e)equally|"
          r"equalcontributions?|共同第一作者|共同一作|同等贡献|贡献相同)")
_ROLE = re.compile(f"(?P<corresponding>{_CORRESPONDING})|(?P<co_first>{_EQUAL})")
_MARKS = r"[*†‡✉§#]"
_SUFFIX = re.compile(r"(?:(?:\d{1,3}|[a-z])(?:,(?:\d{1,3}|[a-z])){0,5})?,?("
                     + _MARKS + r"(?:,?" + _MARKS + r")*)")
_SEPARATOR = r"(?:,?and|,|、|&|和|与|及)"


def _compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold()).translate(
        str.maketrans({"∗": "*", "⁎": "*", "﹡": "*", "⋆": "*"}))


def _front_lines(db, generation, version):
    # Read only the active index. Large PDF coordinate maps are not needed here.
    rows = db.execute("""
        SELECT id,content,
               CASE WHEN json_valid(metadata) THEN json_extract(metadata,'$.page_index') END,
               CASE WHEN json_valid(metadata) THEN json_extract(metadata,'$.version_id') END
        FROM indexed_chunks WHERE generation=? ORDER BY rowid LIMIT 24
    """, (generation,))
    for chunk, text, page, source_version in rows:
        if page != 0 or (source_version and source_version != version):
            continue
        # Do not assign a cited paper's byline to the current one.
        parts = re.split(r"(?im)^\s*(?:references|bibliography|参考文献)\s*$", text, maxsplit=1)
        for line in parts[0].splitlines():
            if line.strip():
                yield chunk, line.strip()
        if len(parts) > 1:
            break


def author_roles(db, paper, version, generation):
    """Return one role list per byline entry, never a global role for a person."""
    names = paper.get("authors") or []
    if not names:
        return
    by_name = {}
    for i, name in enumerate(names):
        if 1 < len(name) <= 80 and name.strip().casefold() not in {"unknown", "未知", "匿名", "anonymous"}:
            by_name.setdefault(_compact(name), i)
    if not by_name:
        return
    lines = list(_front_lines(db, generation, version))
    # Some external metadata expands the middle names on the PDF. Prefer
    # the printed spelling only when a *unique* contraction is present in
    # a marked byline alongside a second exact author. Preserve the conflict.
    printed = {}
    short = defaultdict(list)
    for i in by_name.values():
        words = names[i].split()
        if len(words) >= 3:
            short[_compact(words[0] + words[-1])].append(i)
    for alias, candidates in short.items():
        if len(candidates) != 1 or alias in by_name:
            continue
        idx = candidates[0]
        full = _compact(names[idx])
        if any(full in _compact(line) for _, line in lines):
            continue
        for chunk, line in lines:
            raw = _compact(line)
            if (re.search(re.escape(alias) + r"(?=[\d,*†‡✉§#])", raw)
                    and any(k in raw for k in by_name if by_name[k] != idx)
                    and not re.search(r"@|https?:|orcid", raw)):
                printed[idx] = (" ".join((names[idx].split()[0], names[idx].split()[-1])), (chunk, line))
                by_name.pop(full)
                by_name[alias] = idx
                break
    # Name tokens allow matching squashed PDF text without assigning a note
    # to every author on the same line. Prefer a full name to its substring.
    matcher = re.compile("|".join(map(re.escape, sorted(by_name, key=len, reverse=True))))
    token = r"<\d+>"
    people = token + r"(?:" + _SEPARATOR + token + r")*"
    before = re.compile("(" + people + r")(?:(?:is|are)(?:the)?|为|是|系)?$")
    after = re.compile(r"^(?:[:;,=]|为|是)*(" + people + ")")
    marked, notes = defaultdict(dict), defaultdict(dict)
    claims = defaultdict(dict)
    for chunk, line in lines:
        raw = _compact(line)
        if not raw or len(raw) > 2000:
            continue
        text = matcher.sub(lambda m: f"<{by_name[m[0]]}>", raw.replace("<", " ").replace(">", " "))
        context = (chunk, line)
        if not _ROLE.search(text):
            for m in re.finditer(r"<(\d+)>", text):
                suffix = _SUFFIX.match(text, m.end())
                if suffix:
                    for mark in re.findall(_MARKS, suffix[1]):
                        marked[mark].setdefault(int(m[1]), context)
            continue
        for match in _ROLE.finditer(text):
            role = match.lastgroup
            left, right = text[:match.start()], text[match.end():]
            named = before.search(left) or after.match(right)
            ids = {int(i) for i in re.findall(r"<(\d+)>", named[1])} if named else set()
            if role == "co_first" and re.search(r"firsttwoauthors$|前两位作者$", left):
                ids = {0, 1}
            if ids:
                # An equal-contribution statement about later authors alone
                # does not establish shared first authorship.
                if role == "co_first" and "first" not in match[0] and "一" not in match[0] and (
                        0 not in ids or len(ids) < 2 or not ids.issubset(by_name.values())):
                    continue
                for i in ids:
                    claims[i][role] = [context]
            else:
                # Several notes can occupy the same line, e.g. "* Equal
                # contribution. † Corresponding authors." Require a boundary.
                footnote = re.search(r"(?:^|[.;。；])(" + _MARKS + r")[:.]?(?:theseauthors|denotes?|表示)?$", left)
                if footnote:
                    notes[footnote[1]][role] = context

    for mark, roles in notes.items():
        if len(roles) != 1 or mark not in marked:
            continue
        role, note = next(iter(roles.items()))
        if role == "co_first" and (0 not in marked[mark] or len(marked[mark]) < 2):
            continue
        for i, byline in marked[mark].items():
            claims[i].setdefault(role, [note, byline])
    for i in sorted(by_name.values()):
        roles = []
        if "co_first" in claims[i]:
            roles.append("co_first")
        elif i == 0:
            roles.append("first")
        if "corresponding" in claims[i]:
            roles.append("corresponding")
        evidence = [ref for role in roles for ref in claims[i].get(role, [])]
        if i in printed:
            evidence.append(printed[i][1])
        yield printed[i][0] if i in printed else names[i], roles, list(dict.fromkeys(evidence)), names[i]
