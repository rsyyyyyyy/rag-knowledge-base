import json
from unittest import TestCase
from unittest.mock import patch

from fastapi import HTTPException
import httpx

import graph_openalex as oa
import online_papers as online
import paper_search_fallback as fallback


ATOM = """<feed xmlns="http://www.w3.org/2005/Atom">
<entry>
 <id>http://arxiv.org/abs/1706.03762v7</id><title>Attention Is All You Need</title>
 <published>2017-06-12T00:00:00Z</published><summary>Easy
  to read</summary><author><name>Author A</name></author>
 <link rel="related" title="pdf" href="https://untrusted.invalid/attacker.pdf"/>
</entry></feed>"""
PAPER = {
    "DOI": "10.1234/abc.1", "title": ["Title"], "author": [{"given": "A", "family": "B"}],
    "issued": {"date-parts": [[2023, 1]]}, "abstract": "<jats:p>One &amp; two</jats:p>",
    "link": [{"content-type": "application/pdf", "URL": "https://arxiv.org/pdf/other"}],
}


class OnlinePaperTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(online._pdf_links, clear=True))
        self.enterContext(patch.dict(fallback._cache, clear=True))
        self.enterContext(patch.dict(fallback._next_request, clear=True))
        self.enterContext(patch.object(fallback, "_last_arxiv", -3.0))
        self.enterContext(patch.object(fallback, "sleep"))
        self.search = self.enterContext(patch.object(oa.OpenAlex, "search", side_effect=oa.OpenAlexError("429")))
        self.work = self.enterContext(patch.object(oa.OpenAlex, "work", return_value=None))
        self.stream = self.enterContext(patch.object(httpx, "stream"))

    def respond(self, content, status=200, **headers):
        self.stream.return_value.__enter__.return_value = httpx.Response(status, content=content, headers=headers)

    def test_openalex_title_and_singleton_doi_without_extra_providers(self):
        record = {"id": "https://openalex.org/W1", "doi": "https://doi.org/10.1234/abc.1",
                  "best_oa_location": {"is_oa": True, "pdf_url": "https://aclanthology.org/test.pdf"}}
        self.search.side_effect = None
        self.search.return_value = [record]
        self.work.return_value = record
        paper = online.search_papers("  Deep\nlearning  ")["papers"][0]
        self.search.assert_called_once_with("Deep learning", limit=10)
        self.assertEqual(paper["provider"], "OpenAlex")
        self.assertTrue(paper["can_download"])
        self.assertNotIn("pdf_candidates", paper)
        self.assertEqual(online.search_papers("DOI: 10.1234/AbC.1")["papers"], [paper])
        self.work.assert_called_once_with("10.1234/abc.1")
        self.stream.assert_not_called()

    def test_recent_openalex_download_uses_verified_links_and_expires(self):
        self.search.side_effect = None
        url = "https://aclanthology.org/paper.pdf"
        self.search.return_value = [{"id": "https://openalex.org/W8", "title": "Test",
                                     "best_oa_location": {"is_oa": True, "pdf_url": url}}]
        with patch.object(online, "monotonic", return_value=10):
            self.assertTrue(online.search_papers("Test")["papers"][0]["can_download"])
            with patch.object(online, "download_pdf", return_value=b"%PDF-") as download:
                online.get_paper_pdf("W8")
                download.assert_called_once_with(url)
            self.work.assert_not_called()
        with patch.object(online, "monotonic", return_value=920), self.assertRaises(HTTPException):
            online.get_paper_pdf("W8")
        self.work.assert_called_once_with("W8")

    def test_arxiv_search_cache_and_pdf_do_not_require_openalex_to_recover(self):
        self.respond(ATOM)
        self.enterContext(patch.object(fallback, "_crossref", side_effect=httpx.ReadTimeout("private")))
        paper = online.search_papers("Attention Is All You Need")["papers"][0]
        self.assertEqual(paper["authors"], ["Author A"])
        self.assertEqual(paper["abstract"], "Easy to read")
        self.assertEqual(paper["year"], 2017)
        self.assertEqual(paper["id"], "ARXIV_1706.03762v7")
        self.assertEqual(paper["pdf_url"], "https://arxiv.org/pdf/1706.03762v7")
        self.assertTrue(paper["can_download"])
        with patch.object(online, "download_pdf", return_value=b"%PDF-data") as download:
            response = online.get_paper_pdf(paper["id"])
            self.assertEqual(response.media_type, "application/pdf")
            download.assert_called_once_with(paper["pdf_url"])
        self.work.assert_not_called()
        paper["authors"].clear()
        self.assertEqual(online.search_papers("attention is all you need")["papers"][0]["authors"], ["Author A"])
        self.assertEqual(self.stream.call_count, 1)
        self.assertEqual(self.stream.call_args.args, ("GET", fallback.ARXIV))
        self.assertFalse(self.stream.call_args.kwargs["follow_redirects"])

    def test_arxiv_exact_doi_and_legacy_version(self):
        self.respond(ATOM.replace("1706.03762v7", "hep-ex/0307015v1"))
        result = online.search_papers("https://doi.org/10.48550/arXiv.hep-ex/0307015")["papers"][0]
        self.assertEqual(self.stream.call_args.kwargs["params"], {"id_list": "hep-ex/0307015"})
        with patch.object(online, "download_pdf", return_value=b"%PDF-") as download:
            online.get_paper_pdf(result["id"])
            download.assert_called_once_with("https://arxiv.org/pdf/hep-ex/0307015v1")
        self.search.assert_not_called()

    def test_crossref_only_looks_up_requested_doi_and_never_follows_mining_links(self):
        self.respond(json.dumps({"message": PAPER}))
        paper = online.search_papers("https://doi.org/10.1234/ABC.1")["papers"][0]
        self.assertEqual(self.stream.call_args.args, ("GET", fallback.CROSSREF + "/10.1234/abc.1"))
        self.assertEqual(paper["provider"], "Crossref")
        self.assertEqual(paper["year"], 2023)
        self.assertEqual(paper["authors"], ["A B"])
        self.assertEqual(paper["abstract"], "One & two")
        self.assertFalse(paper["can_download"])
        self.assertIsNone(paper["pdf_url"])
        self.assertEqual(online.search_papers("10.1234/unrelated"), {"papers": []})

    def test_crossref_title_after_arxiv_failure(self):
        self.respond(json.dumps({"message": {"items": [None, PAPER, PAPER]}}))
        with patch.object(fallback, "_arxiv", side_effect=httpx.ReadTimeout("private data")):
            result = online.search_papers("Title")
        self.assertEqual(len(result["papers"]), 1)
        self.assertEqual(result["papers"][0]["source_url"], "https://doi.org/10.1234/abc.1")
        self.assertEqual(self.stream.call_args.kwargs["params"]["query.bibliographic"], "Title")

    def test_exact_published_and_preprint_versions_are_kept_together(self):
        publication = dict(PAPER, title=["Attention is All You Need."], author=[{"given": "Author", "family": "A"}])
        another = dict(PAPER, title=publication["title"], DOI="10.1234/another")

        def response(url, params):
            if url == fallback.ARXIV:
                return ATOM
            return json.dumps({"message": {"items": [another, publication]}})

        with patch.object(fallback, "_request", side_effect=response):
            papers = online.search_papers("Attention Is All You Need")["papers"]
        self.assertEqual(papers[0]["doi"], "https://doi.org/10.1234/abc.1")
        self.assertEqual(papers[1]["doi"], "https://doi.org/10.48550/arXiv.1706.03762")
        self.assertTrue(papers[1]["can_download"])
        self.assertEqual(papers[2]["doi"], "https://doi.org/10.1234/another")

    def test_reject_unsafe_identifiers_before_network_access(self):
        for code in ("ARXIV_../invalid", "ARXIV_1706.03762?key=x", "https://other.invalid/", "W1#"):
            with self.assertRaises(HTTPException) as exc:
                online.get_paper_pdf(code)
            self.assertEqual(exc.exception.status_code, 422)
        with self.assertRaises(HTTPException):
            online.search_papers("10.1234/../abc")
        self.work.assert_not_called()
        self.stream.assert_not_called()

    def test_both_unavailable_or_malformed_does_not_leak_response_or_query(self):
        for bad in ("<!DOCTYPE invalid>private", "<html>private</html>", "{", '["private"]'):
            self.respond(bad)
            with self.assertRaises(HTTPException) as exc:
                online.search_papers("private")
            self.assertEqual(exc.exception.status_code, 503)
            self.assertNotIn("private", exc.exception.detail)
        self.respond("private", 429, **{"Retry-After": "90"})
        with self.assertRaises(fallback.FallbackUnavailable):
            fallback.fallback_papers("another search")
        self.stream.reset_mock()
        with self.assertRaises(fallback.FallbackUnavailable):
            fallback.fallback_papers("third search")
        self.stream.assert_not_called()

    def test_no_matches_and_response_size_limit(self):
        self.respond("", 404)
        self.assertEqual(online.search_papers("10.1234/ok"), {"papers": []})
        self.respond(ATOM)
        with patch.object(fallback, "_MAX_BYTES", 64), self.assertRaises(fallback.FallbackUnavailable):
            fallback.fallback_papers("10.48550/arxiv.1706.03762", "10.48550/arxiv.1706.03762")

    def test_redirects_are_rechecked_and_non_pdf_bodies_rejected(self):
        with patch.object(online.httpx, "Client") as client:
            stream = client.return_value.__enter__.return_value.stream
            stream.return_value.__enter__.return_value = httpx.Response(302, headers={"location": "http://localhost/a"})
            self.assertIsNone(online.download_pdf("https://arxiv.org/pdf/1706.03762"))
            self.assertEqual(stream.call_count, 1)
            stream.return_value.__enter__.return_value = httpx.Response(200, content=b"<html>no pdf</html>")
            self.assertIsNone(online.download_pdf("https://arxiv.org/pdf/1706.03762"))
