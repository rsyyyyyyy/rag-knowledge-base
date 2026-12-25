import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import httpx

import graph_openalex as oa
from online_papers import describe


class OpenAlexTests(unittest.TestCase):
    def setUp(self):
        self.api = oa.OpenAlex()
        for name in ("_cache", "_pending", "_cooldown"):
            self.enterContext(patch.dict(getattr(oa, name), clear=True))
        self.mock = self.enterContext(patch.object(oa, "_client")).return_value.stream
        self.record = {"id": "https://openalex.org/W7", "title": "Universal title",
                       "topics": [{"display_name": "Ecology"}], "referenced_works": ["https://openalex.org/W1"]}

    def response(self, body, status=200, headers=None):
        self.mock.return_value.__enter__.return_value = httpx.Response(status, json=body, headers=headers)

    def test_lookup_by_doi_id_and_url_are_anonymous_and_cannot_override_destination(self):
        self.response(self.record)
        self.assertEqual(self.api.work("https://doi.org/10.1234/AbC?api_key=abc")["title"], self.record["title"])
        args, kwargs = self.mock.call_args
        self.assertEqual(args, ("GET", "https://api.openalex.org/works/https://doi.org/10.1234/abc%3Fapi_key%3Dabc"))
        self.assertEqual(set(kwargs["params"]), {"select"})
        self.assertFalse(kwargs["follow_redirects"])
        self.assertIn("referenced_works", kwargs["params"]["select"])
        self.assertEqual(self.api.work("W7"), self.api.work("https://openalex.org/w7"))
        self.assertEqual(self.mock.call_count, 2)
        with self.assertRaises(oa.OpenAlexError):
            self.api.work("https://untrusted.invalid/W12")
        with self.assertRaises(oa.OpenAlexError):
            self.api.work("10.1234/../test")

    def test_citations_batch_order_and_query_scope(self):
        self.response({"results": [self.record, {"id": "https://openalex.org/W2"}]})
        rows = self.api.batch(["w2", "https://openalex.org/W7", "W2"])
        self.assertEqual([row["id"] for row in rows], ["https://openalex.org/W2", self.record["id"]])
        self.assertEqual(self.mock.call_args.kwargs["params"]["filter"], "openalex:W2|W7")
        self.assertEqual(self.mock.call_args.kwargs["params"]["per_page"], 2)
        self.api.citing("https://openalex.org/W7", 3)
        self.assertEqual(self.mock.call_args.kwargs["params"]["filter"], "cites:W7")
        self.api.title("Plants, form and function,type:article|more")
        self.assertEqual(self.mock.call_args.kwargs["params"]["filter"], "title.search:Plants form and function type article more")
        self.api.search("  人工智能  与\n教育  ")
        self.assertEqual(self.mock.call_args.kwargs["params"]["search"], "人工智能 与 教育")
        self.assertEqual(self.api.batch([]), [])
        for action in (lambda: self.api.batch(["W7|W3"]), lambda: self.api.batch([f"W{i}" for i in range(51)]),
                       lambda: self.api.citing("W7,doi:foo"), lambda: self.api.search("a"),
                       lambda: self.api.search("two words", 10000)):
            with self.assertRaises(oa.OpenAlexError):
                action()
        self.assertEqual(self.mock.call_count, 4)

    def test_batch_dois_drop_injected_filters_and_unrequested_works(self):
        self.response({"results": [dict(self.record, doi="https://doi.org/10.1234/leaf"),
                                   dict(self.record, doi="10.1234/unknown")]})
        results = self.api.references(["10.1234/leaf", "10.1234/seed", "10.2345/no,other:a"])
        self.assertEqual(len(results), 1)
        self.assertEqual(self.mock.call_args.kwargs["params"]["filter"],
                         "doi:https://doi.org/10.1234/leaf|https://doi.org/10.1234/seed")

    def test_limiter_does_not_prevent_nonsearch_lookups(self):
        self.response({}, 429, {"Retry-After": "27"})
        with self.assertRaisesRegex(oa.OpenAlexError, "27 秒"):
            self.api.search("Ecology")
        with self.assertRaisesRegex(oa.OpenAlexError, "已限流"):
            self.api.title("Geology")
        self.assertEqual(self.mock.call_count, 1)
        self.response(self.record)
        self.assertEqual(self.api.work("W7")["title"], self.record["title"])

    def test_failure_does_not_cache_or_echo_details(self):
        self.mock.side_effect = httpx.ReadTimeout("sensitive metadata")
        with self.assertRaisesRegex(oa.OpenAlexError, "超时") as error:
            self.api.search("Ecology")
        self.assertNotIn("sensitive", str(error.exception))
        self.mock.side_effect = None
        self.response({}, 404)
        self.assertIsNone(self.api.work("W7"))
        self.response({"results": [{"id": "https://other.invalid/W1"}]})
        with self.assertRaisesRegex(oa.OpenAlexError, "编号"):
            self.api.search("Ecology")
        self.response({"results": [dict(self.record, abstract_inverted_index={"bad": "value"},
                                        authorships=[{"author": []}], locations=[False], doi=123,
                                        publication_year="unknown", primary_location={"source": 99, "pdf_url": 42})]})
        record = self.api.search("Ecology")[0]
        self.assertEqual(describe(record)["id"], "W7")
        self.assertIsNone(record["primary_location"]["source"])
        self.assertIsNone(record["publication_year"])

    def test_shared_results_are_isolated_and_expire(self):
        self.response(self.record)
        with patch.object(oa, "monotonic", return_value=30):
            self.api.work("W7")["topics"].clear()
            self.assertEqual(oa.OpenAlex().work("W7")["topics"], self.record["topics"])
        self.assertEqual(self.mock.call_count, 1)
        with patch.object(oa, "monotonic", return_value=30 + oa._TTL):
            self.api.work("W7")
        self.assertEqual(self.mock.call_count, 2)

    def test_concurrent_identical_requests_share_one_download(self):
        started, finish = Event(), Event()

        def fetch(*args):
            started.set()
            finish.wait(timeout=2)
            return json.dumps(self.record).encode()

        with patch.object(oa, "_fetch", side_effect=fetch) as request, ThreadPoolExecutor(3) as pool:
            futures = [pool.submit(self.api.work, "W7") for _ in range(3)]
            self.assertTrue(started.wait(timeout=1))
            finish.set()
            for future in futures:
                self.assertEqual(future.result()["id"], self.record["id"])
        self.assertEqual(request.call_count, 1)
