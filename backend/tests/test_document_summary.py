import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException

from document_summary import read_chapter, summary_messages
from model_completion import complete_with_usage
from pdf_text import read_pdf_text


class SummaryTests(unittest.TestCase):
    def test_invalid_pdf_surrogates_do_not_break_model_request(self):
        page = Mock()
        page.extract_text.return_value = "before\ud835 after 数学公式 𝑥"
        with patch("pdf_text.pdfium.PdfDocument", side_effect=RuntimeError), \
                patch("pdf_text.PyPDF2.PdfReader", return_value=SimpleNamespace(pages=[page])):
            text = read_pdf_text(__file__)
        self.assertIn("数学公式 𝑥", text)
        text.encode("utf-8")
        messages, _ = summary_messages("paper.pdf", text + "\udfff", "章\ud835")
        json.dumps(messages, ensure_ascii=False).encode("utf-8")

    def test_whole_document_includes_late_results_and_marks_sampling(self):
        messages, sampled = summary_messages("test", "开头" + "a" * 50000 + "实验结论")
        self.assertTrue(sampled)
        self.assertIn("开头", messages[1]["content"])
        self.assertIn("实验结论", messages[1]["content"])
        self.assertLess(len(messages[1]["content"]), 33000)
        with self.assertRaises(HTTPException):
            summary_messages("paper.pdf", "\0  ")

    def test_chapter_includes_all_batches_and_pins_index(self):
        session = Mock()
        session.read_section.side_effect = [
            {"title": "方法", "evidence": [{"excerpt": "方法中的主要任务"}], "next_offset": 100},
            {"title": "方法", "evidence": [{"excerpt": "本节最后一段"}], "next_offset": None}]
        title, text = read_chapter(session, "paper", "sec", "v", "g")
        self.assertEqual(text, "方法中的主要任务\n\n本节最后一段")
        requests = [c.args[0] for c in session.read_section.call_args_list]
        self.assertEqual([r.offset for r in requests], [0, 100])
        for r in requests:
            self.assertEqual((r.document_id, r.section_id, r.version_id, r.generation), ("paper", "sec", "v", "g"))
        messages, sampled = summary_messages("paper.pdf", text, title)
        self.assertFalse(sampled)
        self.assertIn("主要任务", messages[0]["content"])
        self.assertIn("指定章节：方法", messages[1]["content"])

    def test_stale_or_missing_chapter_never_falls_back_to_full_paper(self):
        session = Mock()
        session.read_section.side_effect = [ValueError("stale"), None]
        for code in (409, 404):
            with self.assertRaises(HTTPException) as err:
                read_chapter(session, "paper", "sec", "v", "g")
            self.assertEqual(err.exception.status_code, code)

    def test_official_summary_uses_responses_and_checks_output(self):
        client = Mock(base_url="https://api.deepseek.com/")
        response = SimpleNamespace(status="completed", output_text="中文摘要", usage=SimpleNamespace(total_tokens=125))
        client.responses.create.return_value = response
        messages, _ = summary_messages("text", "论文方法和实验结果都在这里。")
        with patch("model_completion.record_generation"):
            self.assertEqual(complete_with_usage(client, "deepseek-flash", messages), ("中文摘要", 125))
            client.chat.completions.create.assert_not_called()
            response.output_text = "  "
            with self.assertRaisesRegex(ValueError, "empty response"):
                complete_with_usage(client, "deepseek-flash", messages)
