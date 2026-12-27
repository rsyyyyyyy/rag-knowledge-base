import json
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException, FastAPI
from fastapi.testclient import TestClient
import httpx

from citation_discovery import CitationRequest, citation_list, _resolve
import graph_openalex as oa
from research_discovery import create_discovery_router

TITLE = "A new benchmark for measuring common sense reasoning"
WORK = {"id": "https://openalex.org/W77", "title": TITLE, "doi": "https://doi.org/10.1234/name",
        "publication_year": 2024, "referenced_works": ["W8","W9"]}


class CitationTest(unittest.TestCase):
    def setUp(self):
        for name in ("_cache", "_pending", "_cooldown"):
            self.enterContext(patch.dict(getattr(oa, name), clear=True))
        self.stream = self.enterContext(patch.object(oa, "_client")).return_value.stream
        self.client = oa.OpenAlex()
        self.catalog = self.enterContext(patch("catalog.Catalog"))()
        self.query = self.catalog.connect.return_value.__enter__.return_value.execute.return_value.fetchone
        self.query.return_value = json.dumps({"metadata":{"title": TITLE, "doi": "10.1234/name"}}), "v1"

    def response(self, records, count):
        self.stream.return_value.__enter__.return_value = httpx.Response(
            200, json={"results":records, "meta":{"count":count}})

    def test_reference_order_missing_ids_and_cache(self):
        self.response([{"id":"W9","title":"Second"},{"id":"W8","title":"First"},{"id":"W7"}],3)
        w = dict(WORK, referenced_works=["W8","W9","W8","W10","W77","https://wrong.invalid/W7"])
        self.assertEqual(self.client.citation_page(w,"references",1)[1],3)
        rows,_ = self.client.citation_page(w,"references",1)
        self.assertEqual([r["title"] for r in rows], ["First","Second"])
        self.assertEqual(self.stream.call_count,1)
        self.assertEqual(self.stream.call_args.kwargs["params"]["filter"],"openalex:W8|W9|W10")

    def test_forward_pagination_and_limit(self):
        self.response([{"id":"W12","title":"Another"}],301)
        client=Mock(wraps=self.client)
        client.work.return_value=WORK
        args = dict(online=True,seed_id="d",direction="citations",expected_id="W77")
        r=citation_list(self.catalog,CitationRequest(**args,page=2),client)
        self.assertEqual(r["items"][0]["work_id"],"W12")
        self.assertEqual(r["next_page"],3)
        params=self.stream.call_args.kwargs["params"]
        self.assertEqual((params["filter"],params["per_page"],params["page"]),("cites:W77",100,2))
        self.assertNotIn("abstract_inverted_index",params["select"])
        self.response([],20000)
        r=citation_list(self.catalog,CitationRequest(**args,page=100),client)
        self.assertTrue(r["truncated"])
        self.assertIsNone(r["next_page"])

    def test_offline_endpoint_no_outbound_and_not_found(self):
        app=FastAPI()
        app.include_router(create_discovery_router(self.catalog))
        url="/api/research/discovery/citations"
        req={"seed_id":"d","direction":"references"}
        with TestClient(app) as client, patch("local_references.local_references",return_value=[{"title":"ref"}]):
            self.assertEqual(client.post(url,json=req).json()["items"],[{"title":"ref"}])
            self.assertEqual(client.post(url,json=dict(req,version_id="old")).status_code,409)
            self.assertEqual(client.post(url,json=dict(req,direction="other")).status_code,422)
            self.assertEqual(client.post(url,json=dict(req,page=101)).status_code,422)
            self.query.return_value=None
            self.assertEqual(client.post(url,json=dict(req,online=True)).status_code,409)
        self.stream.assert_not_called()

    def test_missing_title_never_discloses_filename(self):
        self.query.return_value=json.dumps({"metadata":{"filename":"unpublished.pdf"}}),"v1"
        with self.assertRaises(HTTPException) as err:
            citation_list(self.catalog,CitationRequest(seed_id="d",online=True,direction="citations"))
        self.assertEqual(err.exception.status_code,422)
        self.stream.assert_not_called()

    def test_changed_public_work_rejects_mixed_pages(self):
        client=Mock()
        client.work.return_value=WORK
        with self.assertRaises(HTTPException) as err:
            citation_list(self.catalog,CitationRequest(seed_id="d",online=True,direction="citations",page=2,
                                                       expected_id="W700"),client)
        self.assertEqual(err.exception.status_code,409)
        client.citation_page.assert_not_called()

    @patch("paper_search_fallback.fallback_papers")
    def test_title_match_does_not_accept_ambiguous_or_different_authors(self, fallback):
        seed={"doi":"","title":TITLE,"authors":["Andy Li"]}
        client=Mock()
        client.title.return_value=[WORK,dict(WORK,id="W123")]
        with self.assertRaises(HTTPException):
            _resolve(seed,client)
        fallback.assert_not_called()
        client.title.return_value=[dict(WORK,authorships=[{"author":{"display_name":"B. Smith"}}])]
        fallback.return_value=[]
        with self.assertRaises(HTTPException):
            _resolve(seed,client)

    @patch("paper_search_fallback.fallback_papers")
    def test_title_rate_limited_prefer_published_doi_and_verify_returned_work(self, fallback):
        seed={"doi":"","title":TITLE}
        client=Mock()
        client.title.side_effect=oa.OpenAlexError("限流")
        fallback.return_value=[dict(seed,doi="10.48550/arXiv.1234.5678"),dict(seed,doi="10.1234/name")]
        client.work.return_value=WORK
        self.assertEqual(_resolve(seed,client),WORK)
        client.work.assert_called_once_with("10.1234/name")
        client.work.return_value=dict(WORK,title="A different title")
        with self.assertRaises(oa.OpenAlexError):
            _resolve(seed,client)
