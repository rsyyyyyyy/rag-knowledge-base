import tempfile
from pathlib import Path
from unittest import TestCase

from graph_page_checks import check_graph_pages
from pdf_evidence import pdf_version
from test_pdf_structure import layout_pdf


class GraphPageChecks(TestCase):
    def test_continuity_is_separate_from_locating_a_quote(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "uploads"
            folder.mkdir()
            path = folder / "example.pdf"
            layout_pdf(path, [(35, 740, 12, "Forest cover changed."),
                              (35, 600, 12, "River flow was measured.")])
            version = pdf_version(path)
            pdf = folder / (version + ".pdf")
            path.rename(pdf)
            papers = [dict(id="paper", version_id=version)]
            links = [dict(source="paper", proof=dict(id="paper", document_version_id=version,
                          page_index=0, excerpt=quote))
                     for quote in ("Forest cover changed.", "River flow Forest cover", "River flow was measured.")]
            links[-1]["proof"]["document_version_id"] = "old"
            check_graph_pages(root, papers, links)
            self.assertEqual([s["proof"]["page_check"] for s in links],
                             ["continuous", "review_layout", "unavailable"])
            pdf.write_bytes(b"Different file")
            check_graph_pages(root, papers, links)
            self.assertTrue(all(s["proof"]["page_check"] == "unavailable" for s in links))
