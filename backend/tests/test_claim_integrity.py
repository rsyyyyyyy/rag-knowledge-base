"""Cross-domain regression fixtures for claims, provenance and visual readings."""
from unittest import TestCase
from unittest.mock import patch

from academic_writing import _draft_supported, _edit, WritingRequest
from claim_checks import supported, preserves_edit, version_conflict
from experiment_evidence import matched_rows
from local_translation import describe
from research_synthesis import _ground, _local_spans, _checked_item
from visual_checks import checked_answer, table_difference


class MeasurementIntegrity(TestCase):
    def test_dataset_versions_are_not_prefixes(self):
        for requested, other in [("ForestSet", "ForestSet 2.1"), ("Flow-v2", "Flow-v2.1"),
                                 ("BirdTrack1", "BirdTrack10"), ("Orbit-3", "Orbit-4")]:
            with self.subTest(version=requested):
                bad = f"On {other}, the method obtains accuracy of 49.1%."
                self.assertTrue(version_conflict(bad, requested))
                self.assertNotIn("49.1", describe(bad, "实验结果", requested))
                self.assertFalse(_local_spans([dict(id="doc", excerpt=bad)], "实验结果", requested))

    def test_same_paragraph_separate_scopes(self):
        raw = ("On FieldSet, the model achieves an accuracy of 76.1%. "
               "On FieldSet2.0, the model achieves an accuracy of 88.9%.")
        for topic, good, bad in (("FieldSet", "76.1", "88.9"), ("FieldSet2.0", "88.9", "76.1")):
            spans = _local_spans([dict(id="doc", excerpt=raw)], "实验结果", topic)
            self.assertEqual(len(spans), 1)
            self.assertIn(good, spans[0]["excerpt"])
            self.assertNotIn(bad, spans[0]["excerpt"])

    def test_claim_must_match_metric_unit_split_and_subject(self):
        pairs = [
            ("精确率为 80%，召回率为 70%。", "Precision was 70%, recall was 80%."),
            ("耗时 81.5 毫秒", "Accuracy was 81.5%."),
            ("误差提升5%，并且优于基线", "下降 5 个百分点，未优于基线。"),
            ("提高 4.2 个百分点", "Accuracy increased by 4.2 points."),
            ("温度上升 5°C", "Temperature decreased by 5°C."),
            ("模型 AlphaMax 的准确率为 78%。", "BetaNet accuracy 78%. AlphaMax accuracy 71%."),
            ("测试集准确率 70%。", "Training set accuracy 70%."),
            ("指标达到 99.99%。", "We introduce a new predictor and evaluate it."),
            ("浓度为 18 mg/L", "Concentration was 18 g/L."),
        ]
        for text, original in pairs:
            with self.subTest(text=text):
                self.assertFalse(supported(text, [original]))
        self.assertTrue(supported("准确率为 94.2%。", ["The measured accuracy was 94.2%."]))
        self.assertTrue(supported("实验时长为 20 秒。", ["Duration was 20 seconds."]))

    def test_no_scope_transfer_from_another_citation(self):
        self.assertFalse(supported("RiverNet 的准确率为 71%。",
                                   ["We train RiverNet.", "The accuracy was 71%."]))
        original = "On AtlasSet2.0, the reported accuracy was 61.2%."
        item = {"text": "准确率为 61.2%。", "evidence": [{"number": 1, "quote": original}]}
        with self.assertRaises(ValueError):
            _checked_item(item, {1: {"id": "x", "excerpt": original}}, {}, "x", "AtlasSet")

    def test_equal_numbers_cannot_license_a_different_method_or_partition(self):
        cases = [
            ("AlphaNet 的准确率为 71%。", ["AlphaNet has 71% coverage.", "The accuracy of BetaNet is 71%."]),
            ("相对基线 BetaNet 准确率提高 5 个百分点。",
             ["Compared to AlphaNet, accuracy increased by 5 percentage points. BetaNet was also evaluated."]),
            ("测试集准确率为 75%。", ["Accuracy was 75%."]),
            ("模型 A 的准确率为 80%。", ["Model A accuracy was 70%. Model B accuracy was 80%."]),
            ("模型 Alpha 的准确率为 80%。", ["Model Alpha accuracy was 70%. Model Beta accuracy was 80%."]),
            ("模型 A 的准确率为 80%。", ["Model A accuracy was 70%, while model B accuracy was 80%."]),
            ("SageNet 的准确率为 80%。", ["For SageNet, the accuracy is 70%, and for WaveNet, the accuracy is 80%."]),
        ]
        for claim, evidence in cases:
            with self.subTest(claim=claim):
                self.assertFalse(supported(claim, evidence))
        self.assertTrue(supported("模型 A 的测试集准确率为 70%。", ["Model A test set accuracy was 70%."]))

    def test_genuine_quote_does_not_license_a_contradiction(self):
        original = "该方法下降 5 个百分点，未优于基线。"
        item = {"text": "提高 5 个百分点，优于基线。", "evidence": [{"number": 1, "quote": original}]}
        with self.assertRaises(ValueError):
            _ground(item, {1: {"id": "a", "excerpt": original}}, {}, "a")

    def test_false_gains_and_negated_dataset(self):
        self.assertIn("下降 2 点", describe("Compared against the baseline, we lost 2 points on F1.", "实验结果", ""))
        with patch("local_translation._decode", return_value=""):
            reading = describe("The AlphaSet dataset was never used for evaluation.", "数据集", "AlphaSet")
            self.assertNotIn("用于实验评测", reading)

    def test_authorship_and_editor(self):
        refs = {1: {"excerpt": "The measured accuracy was 81.5%."}}
        self.assertFalse(_draft_supported("本研究达到 81.5%。", [1], refs, "本研究尚未做实验", ""))
        self.assertFalse(_draft_supported("Our method achieves 81.5%.", [1], refs, "No experiments.", ""))
        self.assertTrue(_draft_supported("参考文献报告准确率 81.5%。", [1], refs, "尚未做实验", ""))
        self.assertFalse(preserves_edit("Rain increased by 5 mm.", "降雨量减少了 5 米。"))
        self.assertFalse(preserves_edit("A [1] and B [2]", "A [2] and B [1]"))
        self.assertFalse(preserves_edit("A [1](#evidence-1) B [2](#evidence-2)",
                                        "A [2](#evidence-2) B [1](#evidence-1)"))
        self.assertTrue(preserves_edit("The dose increased by 5 mg.", "剂量增加了 5 毫克。"))
        warnings = []
        request = WritingRequest(mode="translate", text="Mass increased by 5 g.")
        self.assertEqual(_edit(request, lambda *a, **kw: "质量减少了 5 kg。", warnings), request.text)
        self.assertTrue(warnings)

    def test_recompute_and_abstain_on_extra_groups(self):
        text = "组别 | 正确率 (%)\nBaseline | 89.2\nOurs | 94.1"
        source = {"citation_number": 1, "excerpt": text}
        reply, rejected = checked_answer("本方法为 40%，下降 49.2 个百分点。", source, [], "table")
        self.assertTrue(rejected)
        self.assertNotIn("40%", reply)
        self.assertIn("4.9 个百分点", reply)
        self.assertFalse(table_difference(text + "\nOther | 73.9"))
        self.assertIn("-2.4", table_difference("组别 | 耗时\nControl | 9.6\nTreatment | 7.2"))
        self.assertFalse(table_difference("组别 | 耗时\nControl | 9.6%\nTreatment | 7.2"))

    def test_grouped_headers_depend_on_geometry_not_column_order(self):
        def source(key, y, tokens):
            raw = " ".join(t for t, _ in tokens)
            words, start = [], 0
            for t, x in tokens:
                words.append(dict(start=start, end=start + len(t), mapped=True, rect=[x-.02, y, x+.02, y+.02]))
                start += len(t)+1
            return dict(id="paper", chunk_id=key, excerpt=raw, page_index=0, source_map=[
                dict(start=0, end=len(raw), words=words, rect=[tokens[0][1]-.02,y,tokens[-1][1]+.02,y+.02])])
        records = [source("d1", .1, [("CityTest3",.35)]), source("d2", .1, [("CityTest",.75)]),
                   source("metrics",.13,[("MAE",.3), ("RMSE",.4), ("MAE",.7), ("RMSE",.8)]),
                   source("row",.16,[("HydroNet",.1), ("0.25",.3), ("0.38",.4), ("0.11",.7), ("0.14",.8)])]
        excerpt = "On CityTest the HydroNet model obtains MAE of 0.11."
        self.assertEqual(matched_rows(records, "citytest", excerpt)[2], {"MAE":"0.11", "RMSE":"0.14"})
        self.assertIsNone(matched_rows(records, "citytest3", excerpt))
        self.assertIsNone(matched_rows(records + [records[-1]], "citytest", excerpt))
        self.assertIsNone(matched_rows(records, "citytest", "HydroNet achieves low losses."))
