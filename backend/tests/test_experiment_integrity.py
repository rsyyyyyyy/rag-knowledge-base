"""Check experiment provenance and diagram constraints without running a model."""
from types import SimpleNamespace
from unittest import TestCase

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from academic_writing import _graph
from experiment_import import router
from test_experiment_import import workbook, zipped


class ImportIntegrityTests(TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def load(self, content, name="cells.csv", params=None):
        response = self.client.post("/api/research/experiments/import",
                                    files={"file": (name, content)}, params=params)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["sheets"][0]

    def test_labelled_and_numeric_first_records_are_retained(self):
        for data in (b"sensor,10\nsensor2,20", b"1,2\n3,4", b"A,8.2%\nB,9.3%"):
            table = self.load(data)
            self.assertEqual(len(table["rows"]), 2)
            self.assertFalse(table["has_header"])
            self.assertTrue(table["header_inferred"])
            self.assertEqual(table["columns"], ["列 1", "列 2"])

    def test_explicit_choice_overrides_header_inference(self):
        table = self.load(b"region,2025\nWest,0.24", params={"has_header": True})
        self.assertTrue(table["has_header"])
        self.assertFalse(table["header_inferred"])
        self.assertEqual(table["columns"], ["region", "2025"])
        table = self.load(b"West,NA\nEast,20", params={"has_header": False})
        self.assertEqual(table["rows"][0], ["West", "NA"])

    def test_stale_cache_is_flagged_even_when_the_value_looks_plausible(self):
        files = workbook()
        sheet = "xl/worksheets/sheet2.xml"
        files[sheet] = files[sheet].replace("<v>0.25</v>", "<v>0.99</v>")
        table = self.load(zipped(files), "measurements.xlsx")
        self.assertEqual(table["formula_count"], 2)
        self.assertEqual(table["missing_cache"], 1)
        self.assertIsNone(table["rows"][1][2])


class DiagramIntegrityTests(TestCase):
    def draw(self, text, nodes, edges):
        warnings = []
        req = SimpleNamespace(text=text, topic="", local=False, diagram_format="mermaid")
        source, graph = _graph(req, lambda *_: {"nodes": nodes, "edges": edges}, warnings)
        self.assertEqual(len(graph["edges"]), source.count(" --> "))
        return source, warnings

    def test_wrong_order_with_valid_schema_is_repaired_from_explicit_arrows(self):
        source, warnings = self.draw("Input → Filter → FFT → Signal",
                                     ["Input", "Filter", "FFT", "Signal"], [[1, 3], [3, 2], [2, 4]])
        self.assertIn("N1 --> N2", source)
        self.assertIn("N2 --> N3", source)
        self.assertNotIn("N3 --> N2", source)
        self.assertTrue(warnings)

    def test_backward_arrows_branches_and_feedback_use_labels_not_node_order(self):
        source, warnings = self.draw("温度 → 控制器 ← 目标值；控制器 -> 加热器 -> 温度",
                                     ["加热器", "目标值", "温度", "控制器"], [[1, 3]])
        for edge in ("N3 --> N4", "N2 --> N4", "N4 --> N1", "N1 --> N3"):
            self.assertIn(edge, source)
        self.assertTrue(warnings)

    def test_extra_nodes_and_incomplete_mixed_prose_do_not_pass_silently(self):
        with self.assertRaises(HTTPException):
            self.draw("A -> B", ["A", "B", "C"], [[1, 2], [2, 3]])
        with self.assertRaises(HTTPException):
            self.draw("预处理：切片 → 去噪。输出保存到数据库。", ["去噪", "切片"], [[1, 2]])
        _, warnings = self.draw("系统完成去噪", ["图像", "滤波器"], [[1, 2]])
        self.assertTrue(warnings)
