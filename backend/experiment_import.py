"""Read bounded experiment tables locally. Never execute formulas or follow external links."""
import csv
from datetime import datetime, timedelta
import io
import math
import posixpath
import re
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED, ZIP_STORED
from zlib import error as ZlibError

from fastapi import APIRouter, HTTPException, UploadFile

router = APIRouter()
MAX_FILE = 5 * 1024 * 1024
MAX_ROWS = 5000
MAX_COLUMNS = 100
MAX_CELLS = 100_000
MAX_CHARS = 4_000_000
MAX_SHEETS = 20
NUMBER = re.compile(r"[+-]?(?:(?:0|[1-9]\d*)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)


def _invalid(message):
    raise HTTPException(422, message)


def _value(text):
    text = text.strip()
    if not text:
        return None
    if len(text) > 4096:
        _invalid("单个单元格不能超过 4096 个字符。")
    # Preserve textual identifiers with leading zeros or more than 15 digits.
    if NUMBER.fullmatch(text):
        number = float(text)
        if math.isfinite(number) and abs(number) <= 2**53 - 1:
            return int(number) if number.is_integer() else number
    return text


def _csv_rows(data, extension):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("gb18030")
    if "\x00" in text:
        _invalid("未能识别为文本表格，请另存为 UTF-8 CSV。")
    sep = "\t"
    if extension == "csv":
        sample = text[:8192].strip()
        try:
            sep = csv.Sniffer().sniff(sample, delimiters=",\t;").delimiter
        except csv.Error:
            sep = ","
    for row in csv.reader(io.StringIO(text, newline=""), delimiter=sep, strict=True):
        if len(row) > MAX_COLUMNS:
            _invalid("每个工作表最多 100 列。")
        yield [_value(cell) for cell in row]


def _xml(book, path):
    # Only inspect the data parts. Reject DTDs before parsing, including disguised
    # non-UTF-8 documents, and bound XML depth and element count as well as bytes.
    data = book.read(path)
    if b"\0" in data or b"<!DOCTYPE" in data.upper():
        _invalid("Excel 文件包含不支持的 XML 内容，请另存为标准 .xlsx。")
    data.decode("utf-8-sig")
    depth = count = 0
    parser = ET.iterparse(io.BytesIO(data), events=("start", "end"))
    for event, elem in parser:
        if event == "start":
            depth += 1
            count += 1
            if depth > 80 or count > 400_000:
                _invalid("Excel 文件结构过于复杂，请仅保留实验数据。")
            elem.tag = elem.tag.rsplit("}", 1)[-1]
        else:
            depth -= 1
    return parser.root


def _rich_text(node):
    if node is None:
        return ""
    return "".join(t.text or "" for t in node.findall("t") + node.findall("r/t"))


def _formats(styles):
    custom = {int(n.get("numFmtId")): n.get("formatCode", "") for n in styles.findall("numFmts/numFmt")}
    result = []
    for xf in styles.findall("cellXfs/xf"):
        fmt = int(xf.get("numFmtId", "0"))
        code = re.sub(r'"[^"]*"|\\.', "", custom.get(fmt, ""))
        if fmt in (9, 10) or "%" in code:
            result.append("percent")
        elif fmt in (14, 15, 16, 17, 22) or re.search(r"y{2,}|d{2,}", code, re.I):
            result.append("date")
        else:
            result.append(None)
    return result


def _excel_value(cell, shared, formats, epoch):
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        return _value(_rich_text(cell.find("is")))
    text = cell.findtext("v")
    if not text or kind == "e":
        return None
    if kind == "s":
        index = int(text)
        if not 0 <= index < len(shared):
            _invalid("Excel 工作表引用了无效的文本索引。")
        return _value(shared[index])
    if kind == "b":
        return "TRUE" if text == "1" else "FALSE"
    value = _value(text)
    index = int(cell.get("s", "0"))
    if kind == "n" and isinstance(value, (int, float)) and 0 <= index < len(formats):
        if formats[index] == "percent":
            return f"{value * 100:.13g}%"
        if formats[index] == "date":
            # Excel's 1900 calendar includes an extra leap day.
            days = value + (1 if epoch.year == 1899 and 0 < value < 60 else 0)
            date = epoch + timedelta(days=days)
            return date.isoformat(" ", "seconds") if date.time() != datetime.min.time() else date.date().isoformat()
    return value


def _excel_rows(sheet, shared, formats, epoch, metadata):
    for row in sheet.iterfind("sheetData/row"):
        result = []
        for cell in row.iterfind("c"):
            ref = cell.get("r")
            col = len(result) + 1
            if ref:
                address = re.fullmatch(r"([A-Z]{1,3})[1-9]\d*", ref)
                if not address:
                    _invalid("Excel 单元格位置无效。")
                col = 0
                for letter in address[1]:
                    col = col * 26 + ord(letter) - 64
            value = _excel_value(cell, shared, formats, epoch)
            if cell.find("f") is not None:
                # Excel stores the last calculated value separately from the
                # formula. Its freshness cannot be established from the XML.
                metadata["formula_count"] += 1
                if value is None:
                    metadata["missing_cache"] += 1
            if col > MAX_COLUMNS:
                if value is None:
                    continue
                _invalid("每个工作表最多 100 列，请移除多余列。")
            if col <= len(result):
                _invalid("Excel 工作表存在重复或乱序单元格。")
            result.extend([None] * (col - len(result) - 1))
            result.append(value)
        yield result


def _workbook(data):
    with ZipFile(io.BytesIO(data)) as book:
        parts = book.infolist()
        if (len(parts) > 1000 or sum(p.file_size for p in parts) > 32 * 1024 * 1024
                or any(p.file_size > 12 * 1024 * 1024 for p in parts)):
            _invalid("Excel 解压后过大，请仅保留数据或改用 CSV。")
        names = set(book.namelist())
        if len(names) != len(parts) or any(p.flag_bits & 1 or p.compress_type not in (ZIP_DEFLATED, ZIP_STORED)
                                          for p in parts):
            _invalid("不支持加密或非标准 Excel 文件。")
        workbook = _xml(book, "xl/workbook.xml")
        rels = _xml(book, "xl/_rels/workbook.xml.rels")
        targets = {
            rel.get("Id"): posixpath.normpath(posixpath.join("/xl", rel.attrib["Target"])).lstrip("/")
            for rel in rels if rel.get("TargetMode", "Internal") == "Internal"
            and rel.get("Type", "").endswith("/worksheet")
        }
        shared = [_rich_text(si) for si in _xml(book, "xl/sharedStrings.xml").iterfind("si")] \
            if "xl/sharedStrings.xml" in names else []
        formats = _formats(_xml(book, "xl/styles.xml")) if "xl/styles.xml" in names else []
        props = workbook.find("workbookPr")
        uses_1904 = props is not None and props.get("date1904") in ("1", "true")
        epoch = datetime(1904, 1, 1) if uses_1904 else datetime(1899, 12, 30)
        seen = set()
        for sheet in workbook.iterfind("sheets/sheet"):
            if sheet.get("state", "visible") != "visible":
                continue
            rel_id = next((v for k, v in sheet.attrib.items() if k.endswith("}id")), None)
            path = targets.get(rel_id)
            if not path:
                continue  # e.g. a chart sheet, not a table
            if not path.startswith("xl/worksheets/") or path in seen:
                _invalid("Excel 工作表引用异常。")
            seen.add(path)
            metadata = {"formula_count": 0, "missing_cache": 0}
            yield sheet.attrib["name"][:120], _excel_rows(_xml(book, path), shared, formats, epoch, metadata), metadata


def _headers(values):
    names, seen = [], set()
    for i, value in enumerate(values, 1):
        base = str(value) if value is not None else f"列 {i}"
        name = base
        suffix = 1
        while name in seen:
            suffix += 1
            name = f"{base} ({suffix})"
        seen.add(name)
        names.append(name)
    return names


def _looks_numeric(value):
    if isinstance(value, (int, float)):
        return True
    return isinstance(value, str) and bool(re.fullmatch(
        r"[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*[%％]?", value))


def _tables(sheets, has_header=None):
    tables = []
    cells = chars = 0
    for name, rows, metadata in sheets:
        columns, data = [], []
        for row in rows:
            if not any(v is not None for v in row):
                continue
            chars += sum(len(v) for v in row if isinstance(v, str))
            if chars > MAX_CHARS:
                _invalid("表格文本内容过多，请拆分后再试。")
            if not columns:
                with_header = has_header if has_header is not None else not any(map(_looks_numeric, row))
                columns = _headers(row if with_header else [None] * len(row))
                if with_header:
                    continue
            if len(data) >= MAX_ROWS:
                _invalid("每个工作表最多 5000 条数据。")
            if any(v is not None for v in row[len(columns):]):
                _invalid(f"工作表「{name}」的数据列超过表头，请检查首行标题与分隔符。")
            cells += len(columns)
            if cells > MAX_CELLS:
                _invalid("表格合计不能超过 10 万个数据单元格。")
            data.append(row[:len(columns)] + [None] * max(0, len(columns) - len(row)))
        if not data:
            continue
        if len(tables) >= MAX_SHEETS:
            _invalid("最多导入 20 个非空工作表。")
        tables.append({"name": name, "columns": columns, "rows": data,
                       "has_header": with_header, "header_inferred": has_header is None, **metadata})
    if not tables:
        _invalid("没有可用数据。请将列名放在首行，并填写至少一条数据。公式请先在 Excel 中计算并保存。")
    return tables


@router.post("/api/research/experiments/import")
def import_experiments(file: UploadFile, has_header: bool | None = None):
    filename = posixpath.basename((file.filename or "").replace("\\", "/"))
    name, _, extension = filename.rpartition(".")
    extension = extension.lower()
    if extension not in {"csv", "tsv", "xlsx"}:
        raise HTTPException(415, "请选择 CSV、TSV 或 Excel (.xlsx) 文件。旧版 .xls 请先另存为 .xlsx。")
    data = file.file.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise HTTPException(413, "数据文件不能超过 5 MB，请拆分后再试。")
    try:
        sheets = _workbook(data) if extension == "xlsx" else [(name[:120] or "数据", _csv_rows(data, extension), {})]
        return {"sheets": _tables(sheets, has_header)}
    except (BadZipFile, ZlibError, ET.ParseError, KeyError, LookupError, TypeError, ValueError,
            csv.Error, OverflowError, EOFError, NotImplementedError) as exc:
        raise HTTPException(422, "无法解析数据，请检查文件格式、编码或是否加密。建议另存为 UTF-8 CSV 或 .xlsx。") from exc
