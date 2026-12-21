"""Run from backend with: python -m unittest discover -s tests -p test_metadata.py."""
import io
from unittest import TestCase
from unittest.mock import patch

import metadata_enrichment
from metadata_enrichment import (
    build_metadata_updates,
    extract_pdf_metadata,
    normalize_doi,
    title_similarity,
)


def make_pdf(text, title=None, *, lines=None):
    from PyPDF2 import PdfWriter
    from PyPDF2.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    writer.add_blank_page(540, 700)
    page = writer.pages[-1]
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    content = DecodedStreamObject()
    commands = [
        f"BT /F1 {size} Tf 42 {y} Td ({value}) Tj ET"
        for size, y, value in (lines or [(12, 560, text)])
    ]
    content.set_data("\n".join(commands).encode("ascii"))
    writer.add_metadata({"/CreationDate": "D:20180101000000"})
    page[NameObject("/Contents")] = writer._add_object(content)
    if title:
        writer.add_metadata({"/Title": title})
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


class MetadataEnrichmentTest(TestCase):
    def test_normalize_doi_accepts_urls_prefixes_and_trailing_punctuation(self):
        self.assertEqual(normalize_doi("https://doi.org/10.1234/ABC.1"), "10.1234/abc.1")
        self.assertEqual(normalize_doi("doi: 10.1234/abc.1."), "10.1234/abc.1")
        self.assertEqual(normalize_doi("not a doi"), "")

    def test_title_similarity_ignores_punctuation_and_case(self):
        self.assertGreater(
            title_similarity("Attention Is All You Need!", "attention is all you need"),
            0.99,
        )
        self.assertLess(title_similarity("A Study of Retrieval", "Unrelated Paper"), 0.5)

    def test_extract_pdf_metadata_reads_title_and_doi(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory(prefix="metadata-pdf-") as directory:
            path = Path(directory) / "paper.pdf"
            path.write_bytes(make_pdf("doi: 10.1234/example.2024", title="A Useful Paper"))
            metadata = extract_pdf_metadata(path)
        self.assertEqual(metadata["title"], "A Useful Paper")
        self.assertEqual(metadata["doi"], "10.1234/example.2024")

    @patch.object(metadata_enrichment, "lookup_openalex")
    @patch.object(metadata_enrichment, "lookup_crossref")
    @patch.object(metadata_enrichment, "extract_pdf_metadata")
    def test_fills_only_missing_fields_from_sources(self, pdf, crossref, openalex):
        pdf.return_value = {"doi": "10.1234/example"}
        crossref.return_value = {
            "title": "A Study", "authors": ["Ada Lovelace"], "year": 2024,
            "venue": "Journal of Tests", "doi": "10.1234/example",
        }
        openalex.return_value = {"citation_count": 12, "abstract": "An abstract"}
        updates = build_metadata_updates({"filename": "paper.pdf"}, None)
        self.assertEqual(updates["doi"], "10.1234/example")
        self.assertEqual(updates["title"], "A Study")
        self.assertEqual(updates["authors"], ["Ada Lovelace"])
        self.assertEqual(updates["author"], "Ada Lovelace")
        self.assertEqual(updates["year"], 2024)
        self.assertEqual(updates["venue"], "Journal of Tests")
        self.assertEqual(updates["citation_count"], 12)
        self.assertIn("crossref", updates["metadata_source"])
        self.assertIn("metadata_checked_at", updates)

    @patch.object(metadata_enrichment, "lookup_openalex", return_value={})
    @patch.object(metadata_enrichment, "lookup_crossref", return_value={})
    @patch.object(metadata_enrichment, "extract_pdf_metadata", return_value={})
    def test_does_not_overwrite_existing_values(self, _pdf, _crossref, _openalex):
        existing = {
            "filename": "paper.pdf", "title": "My Title", "authors": ["Me"],
            "year": 2020, "venue": "My Venue", "doi": "10.1234/mine",
        }
        updates = build_metadata_updates(existing, None)
        for key in ("title", "authors", "author", "year", "venue", "doi"):
            self.assertNotIn(key, updates)
        self.assertIn("metadata_checked_at", updates)

    @patch.object(metadata_enrichment, "lookup_openalex")
    @patch.object(metadata_enrichment, "lookup_crossref")
    @patch.object(metadata_enrichment, "extract_pdf_metadata", return_value={})
    def test_overwrite_replaces_existing_values(self, _pdf, crossref, openalex):
        crossref.return_value = {"title": "New Title", "year": 2025}
        openalex.return_value = {"venue": "New Venue"}
        updates = build_metadata_updates(
            {"filename": "paper.pdf", "title": "Old", "year": 2000, "doi": "10.1234/mine"},
            None, overwrite=True,
        )
        self.assertEqual(updates["title"], "New Title")
        self.assertEqual(updates["year"], 2025)
        self.assertEqual(updates["venue"], "New Venue")

    @patch.object(metadata_enrichment, "lookup_openalex")
    @patch.object(metadata_enrichment, "lookup_crossref", return_value={})
    @patch.object(metadata_enrichment, "extract_pdf_metadata")
    def test_unresolved_pdf_doi_falls_back_to_title_search(self, pdf, _crossref, openalex):
        pdf.return_value = {
            "doi": "10.1145/3770855.3817494ccs", "title": "AgentProcessBench",
        }
        openalex.side_effect = [
            {},
            {"title": "AgentProcessBench", "doi": "10.1145/3770855.3817494", "year": 2025},
        ]
        updates = build_metadata_updates({"filename": "AgentProcessBench.pdf"}, None)
        self.assertEqual(updates["doi"], "10.1145/3770855.3817494")
        self.assertEqual(updates["year"], 2025)

    @patch.object(metadata_enrichment, "lookup_openalex")
    @patch.object(metadata_enrichment, "lookup_crossref", return_value={})
    @patch.object(metadata_enrichment, "extract_pdf_metadata")
    def test_placeholder_doi_is_ignored(self, pdf, crossref, openalex):
        pdf.return_value = {"doi": "10.1145/nnnnnnn.nnnnnnn", "title": "A Real Title"}
        openalex.return_value = {"title": "A Real Title", "doi": "10.1145/real.1"}
        updates = build_metadata_updates({"filename": "paper.pdf"}, None)
        self.assertEqual(updates["doi"], "10.1145/real.1")
        crossref.assert_not_called()

    @patch.object(metadata_enrichment, "_get_json")
    def test_openalex_accepts_short_filename_prefix(self, get_json):
        get_json.return_value = {"results": [{
            "title": "Multi-Agent-as-Judge: Aligning LLM-Agent-Based Automated Evaluation",
            "publication_year": 2026,
            "doi": "https://doi.org/10.18653/v1/2026.acl-long.790",
            "authorships": [{"author": {"display_name": "A. Author"}}],
            "primary_location": {"source": {"display_name": "ACL"}},
            "cited_by_count": 5,
        }]}
        result = metadata_enrichment.lookup_openalex(title="Multi-Agent as Judge")
        self.assertEqual(result["year"], 2026)
        self.assertEqual(result["doi"], "10.18653/v1/2026.acl-long.790")
        self.assertEqual(result["authors"], ["A. Author"])

    @patch.object(metadata_enrichment, "_get_json", side_effect=AssertionError("unexpected network"))
    def test_local_front_page_with_empty_properties(self, network):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "AML.pdf"
            path.write_bytes(make_pdf("", lines=[
                (16, 630, "Asymmetric Multimodal Learning with"),
                (16, 611, "Residual Decomposition"),
                (12, 583, "Yuxuan Zhai1, Zongwei Li1,* and Longfei Liu2"),
                (10, 561, "1 Example University"),
                (12, 520, "Abstract"),
                (10, 500, "Wang et al. 2019 studied this problem."),
                (9, 35, "Findings of the Association for Computational Linguistics: EMNLP 2026, pages 1-12"),
            ]))
            updates = build_metadata_updates({"filename": "AML.pdf", "title": "AML"}, path, online=False)
        self.assertEqual(updates["title"], "Asymmetric Multimodal Learning with Residual Decomposition")
        self.assertEqual(updates["authors"], ["Yuxuan Zhai", "Zongwei Li", "Longfei Liu"])
        self.assertEqual(updates["year"], 2026)
        self.assertTrue(updates["venue"].endswith("EMNLP 2026"))
        self.assertEqual(updates["metadata_source"], "pdf")
        network.assert_not_called()

    def test_creation_date_and_references_are_not_publication_metadata(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            path.write_bytes(make_pdf("", lines=[
                (15, 630, "Evaluation of a New Method"),
                (11, 602, "Anonymous Authors"),
                (10, 570, "Abstract"),
                (10, 550, "Earlier studies by Wang et al. 2024"),
                (10, 125, "References"),
                (10, 105, "Li. Proceedings of Example Conference 2022. doi: 10.1111/example"),
            ]))
            updates = build_metadata_updates({}, path, online=False)
        for field in ("year", "authors", "doi"):
            self.assertNotIn(field, updates)

    @patch.object(metadata_enrichment, "extract_pdf_metadata")
    def test_preserve_manual_short_title_and_single_author(self, pdf):
        pdf.return_value = {"title": "Expanded Title", "authors": ["Other Person"], "year": 2026}
        updates = build_metadata_updates({
            "filename": "AML.pdf", "title": "AML", "author": "李明", "metadata_source": "manual",
        }, online=False)
        self.assertEqual(updates["year"], 2026)
        for field in ("title", "author", "authors"):
            self.assertNotIn(field, updates)

    @patch.object(metadata_enrichment, "lookup_openalex", return_value={})
    @patch.object(metadata_enrichment, "lookup_crossref")
    @patch.object(metadata_enrichment, "extract_pdf_metadata")
    def test_reject_another_papers_doi(self, pdf, crossref, openalex):
        pdf.return_value = {"title": "Study of Intent Recognition", "doi": "10.1111/other", "year": 2026}
        crossref.return_value = {"title": "Particle Physics", "authors": ["Other Person"], "year": 2019}
        updates = build_metadata_updates({})
        self.assertEqual(updates["year"], 2026)
        self.assertNotIn("authors", updates)
        self.assertNotIn("doi", updates)
        openalex.assert_called_with(title="Study of Intent Recognition")

    def test_recheck_legacy_failure_and_explicit_retry(self):
        needs = metadata_enrichment.metadata_needs_enrichment
        meta = build_metadata_updates({"filename": "AML.pdf"}, online=False)
        self.assertFalse(needs(meta))
        self.assertTrue(needs(meta, retry=True))
        meta.pop("metadata_extraction_version")
        self.assertTrue(needs(meta))
        self.assertFalse(needs({"metadata_source": "manual"}, force=True))

    def test_abbreviated_title_in_hashed_pdf_and_printed_byline(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ("abc123" * 10 + ".pdf")
            path.write_bytes(make_pdf("", title="AML", lines=[
                (18, 625, "Asymmetric Multimodal Learning"),
                (12, 590, "Li Ming1 and Zhang Hong2"),
                (10, 575, "1 Example University"),
                (11, 510, "Abstract"),
                (9, 26, "Published online: January 10, 2025"),
            ]))
            updates = build_metadata_updates({"filename": "AML.pdf"}, path, online=False)
        self.assertEqual(updates["title"], "Asymmetric Multimodal Learning")
        self.assertEqual(updates["authors"], ["Li Ming", "Zhang Hong"])
        self.assertEqual(updates["year"], 2025)
