"""Exercise local table uploads without the language model or the document index."""
import io
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

from fastapi import FastAPI
from fastapi.testclient import TestClient

import experiment_import


def workbook():
    return {
        "xl/workbook.xml": """<workbook xmlns:r='urn:r' xmlns='urn:xlsx'><sheets>
          <sheet name='主实验' r:id='id2'/><sheet name='消融' r:id='id1'/>
          <sheet name='空表' r:id='id3'/></sheets></workbook>""",
        "xl/_rels/workbook.xml.rels": """<Relationships>
          <Relationship Id='id1' Type='urn:rel/worksheet' Target='worksheets/sheet1.xml'/>
          <Relationship Id='id2' Type='urn:rel/worksheet' Target='/xl/worksheets/sheet2.xml'/>
          <Relationship Id='id3' Type='urn:rel/worksheet' Target='/xl/worksheets/sheet3.xml'/>
          </Relationships>""",
        "xl/sharedStrings.xml": """<sst><si><r><t>方</t></r><r><t>法</t></r></si><si><t>F1</t></si></sst>""",
        "xl/styles.xml": """<styleSheet><cellXfs><xf numFmtId='0'/>
          <xf numFmtId='10'/><xf numFmtId='14'/></cellXfs></styleSheet>""",
        "xl/worksheets/sheet1.xml": """<worksheet><sheetData>
          <row><c t='s'><v>0</v></c><c t='s'><v>1</v></c></row>
          <row><c t='inlineStr'><is><t>对照</t></is></c><c><v>17.5</v></c></row>
          </sheetData></worksheet>""",
        "xl/worksheets/sheet2.xml": """<worksheet xmlns='urn:xlsx'><sheetData>
          <row><c r='A1' t='s'><v>0</v></c><c r='C1' t='s'><v>1</v></c></row>
          <row><c r='A2' t='inlineStr'><is><t>方法 A</t></is></c>
          <c r='C2' s='1'><f>1/4</f><v>0.25</v></c></row>
          <row><c r='A3' s='2'><v>44562</v></c><c r='C3'><f>1+1</f></c></row>
          </sheetData></worksheet>""",
        "xl/worksheets/sheet3.xml": "<worksheet><sheetData/></worksheet>",
    }


def zipped(parts):
    output = io.BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for path, text in parts.items():
            archive.writestr(path, text)
    return output.getvalue()


class ExperimentImportTest(TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(experiment_import.router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def upload(self, name, content, status=200):
        response = self.client.post("/api/research/experiments/import", files={"file": (name, content)})
        self.assertEqual(response.status_code, status, response.text[:500])
        return response.json()

    def test_csv_padding_names_and_values(self):
        data = '\ufeff模型,F1,F1,,步长\n\n"A,1",84.73%,0,001,1e-3\nB,-2\n'
        sheet, = self.upload("data.CSV", data.encode())["sheets"]
        self.assertEqual(sheet["columns"], ["模型", "F1", "F1 (2)", "列 4", "步长"])
        self.assertEqual(sheet["rows"], [["A,1", "84.73%", 0, "001", .001], ["B", -2, None, None, None]])

    def test_csv_encoding(self):
        for name, sep, enc in [("表.csv", ";", "gb18030"), ("表.tsv", "\t", "utf-16")]:
            data = f"方法{sep}分数\n对照{sep}2.5"
            sheet, = self.upload(name, data.encode(enc))["sheets"]
            self.assertEqual(sheet["rows"], [["对照", 2.5]])

    def test_xlsx_sheet_order_sparse_columns_and_cached_formulas(self):
        one, two = self.upload("results.xlsx", zipped(workbook()))["sheets"]
        self.assertEqual(one["name"], "主实验")
        self.assertEqual(one["columns"], ["方法", "列 2", "F1"])
        self.assertEqual(one["rows"], [["方法 A", None, "25%"], ["2022-01-01", None, None]])
        self.assertEqual(two["rows"], [["对照", 17.5]])

    def test_validation(self):
        self.upload("test.xls", b"abc", 415)
        self.upload("test.xlsx", b"abc", 422)
        self.upload("test.csv", b"a,b\n", 422)
        self.upload("test.csv", b"a,b\n1,2,3\n", 422)
        self.upload("test.csv", b'a,b\n"broken,2', 422)
        with patch.object(experiment_import, "MAX_FILE", 2):
            self.upload("too-large.csv", b"a,b\nc,1\n", 413)
        with patch.object(experiment_import, "MAX_CELLS", 1):
            self.upload("too-many.csv", b"a,b\nc,1\n", 422)

    def test_xlsx_rejects_unsafe_xml_and_invalid_positions(self):
        for xml in ["<!DOCTYPE x><worksheet/>",
                    "<worksheet><sheetData><row><c r='XFD2'><v>1</v></c></row></sheetData></worksheet>"]:
            parts = workbook()
            parts["xl/worksheets/sheet2.xml"] = xml
            self.upload("data.xlsx", zipped(parts), 422)
