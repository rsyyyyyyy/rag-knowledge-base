"""One-hop expansion contracts. No live network or changes to the catalog."""
import json
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from graph_expand import ExpandRequest, LookupRequest, expand, lookup_paper, preview
from graph_openalex import OpenAlex, OpenAlexError


def work(wid, title, doi="", refs=(), *, author="Ada Meyer"):
    return {
        "id": "https://openalex.org/" + wid,
        "title": title,
        "publication_year": 2024,
        "doi": "https://doi.org/" + doi if doi else None,
        "authorships": [{"author": {"display_name": author}}],
        "referenced_works": ["https://openalex.org/" + ref for ref in refs],
    }


def seed(sid="a", title="Orchard pollination in alpine forests", doi="10.1234/tree"):
    return {
        "id": sid, "title": title, "filename": sid + ".pdf", "authors": ["Ada Meyer"],
        "year": 2024, "doi": doi, "keywords": title.split()[:2],
        "abstract": "PRIVATE ABSTRACT", "facts": [], "references": [],
    }


def kinds(candidate):
    return {(edge["seed_id"], edge["kind"]) for edge in candidate["relations"]}


class GraphExpansionTests(TestCase):
    def setUp(self):
        self.local = [seed()]
        self.library = []
        self.api = Mock(spec=OpenAlex)
        self.api.work.return_value = None
        for method in (self.api.title, self.api.search, self.api.batch, self.api.citing, self.api.references):
            method.return_value = []
        self.load = self.enterContext(patch("graph_expand.load_seeds", return_value=(self.local, self.library)))

    def discover(self, **opts):
        if "external_id" not in opts:
            opts.setdefault("document_ids", [p["id"] for p in self.local])
        return expand(None, ExpandRequest(**opts), self.api)

    def test_preview_is_local_and_requests_never_include_raw_text(self):
        proof = {"page_index": 4, "excerpt": "PRIVATE METHODS SECTION"}
        self.local[0]["facts"] = [{"kind": "method", "role": "compares", "label": "PollenNet",
                                   "reference_numbers": [7], "proof": proof}]
        self.local[0]["references"] = [{"title": "PRIVATE REFERENCE TEXT", "doi": "10.2345/fern",
                                        "number": 7, "arxiv": "", "proof": proof}]
        with patch("graph_expand.OpenAlex", side_effect=AssertionError("network during preview")):
            plan = preview(None, ExpandRequest(document_ids=["a"]))
        self.assertNotIn("PRIVATE", json.dumps(plan))
        self.assertIn("PollenNet", plan["queries"])
        self.assertIn("10.2345/fern", plan["reference_dois"])
        self.api.work.side_effect = {"10.1234/tree": work("W1", self.local[0]["title"]),
                                     "10.2345/fern": work("W2", "A new pollen classifier", "10.2345/fern")}.get
        result = self.discover()
        self.assertNotIn("PRIVATE", str(self.api.method_calls))
        self.assertNotIn("a.pdf", str(self.api.method_calls))
        item = result["candidates"][0]
        self.assertIn(("a", "reference"), kinds(item))
        baseline = next(e for e in item["relations"] if e["kind"] == "baseline")
        self.assertEqual(baseline["proof"], proof)

    def test_distinct_fields_keep_independent_groups_and_cover_both_with_two_slots(self):
        self.local.extend([seed("b", "Orchard pollination across urban landscapes", "10.1234/bee"),
                           seed("c", "星系旋转曲线与暗物质分布", "10.1234/galaxy")])
        self.api.work.side_effect = {
            "10.1234/tree": work("W1", self.local[0]["title"], refs=["W5", "W6"]),
            "10.1234/bee": work("W2", self.local[1]["title"], refs=["W5", "W6"]),
            "10.1234/galaxy": work("W3", self.local[2]["title"], refs=["W7"]),
        }.get
        self.api.batch.return_value = [work("W5", "Orchard pollination and crop growth"),
                                       work("W6", "Orchard pollination in northern forests"),
                                       work("W7", "暗物质晕的几何结构")]
        result = self.discover(limit=2)
        self.assertEqual({frozenset(g["ids"]) for g in result["groups"]},
                         {frozenset(["a", "b"]), frozenset(["c"])})
        self.assertEqual(result["total"], 3)
        self.assertEqual(len(result["candidates"]), 2)
        space = next(c for c in result["candidates"] if c["id"] == "W7")
        self.assertIn(("c", "reference"), kinds(space))
        self.assertEqual({sid for sid, _ in kinds(space)}, {"c"})

    def test_a_weak_overlap_cannot_take_the_only_slot_of_another_field(self):
        from graph_expand import _by_direction
        candidates = [
            {"id": "W1", "relations": [{"seed_id": "a", "kind": "baseline"},
                                       {"seed_id": "b", "kind": "topic"}]},
            {"id": "W2", "relations": [{"seed_id": "a", "kind": "reference"}]},
            {"id": "W3", "relations": [{"seed_id": "b", "kind": "cited"}]},
        ]
        result = _by_direction(candidates, [{"ids": ["a"]}, {"ids": ["b"]}])
        self.assertEqual([c["id"] for c in result], ["W1", "W3", "W2"])

    def test_high_scoring_field_cannot_exhaust_all_candidate_slots(self):
        from graph_expand import _by_direction
        rows = [{"id": str(i), "relations": [{"seed_id": "a" if i < 50 else "b", "kind": "reference"}]}
                for i in range(60)]
        results = _by_direction(rows, [{"ids": ["a", "c", "d"]}, {"ids": ["b"]}])
        self.assertGreaterEqual(sum(p["relations"][0]["seed_id"] == "b" for p in results[:24]), 6)
        self.assertEqual(len({p["id"] for p in results}), 60)

    def test_frequent_research_terms_remain_valid_when_in_both_titles(self):
        self.api.search.return_value = [work("W" + str(n), "Orchard pollination study " + str(n)) for n in range(12)]
        self.assertTrue(self.discover()["candidates"])

    def test_search_rate_limit_keeps_reference_and_inverse_citation_directions(self):
        self.api.work.return_value = work("W1", self.local[0]["title"], refs=["W2", "W8", "W9"])
        self.api.search.side_effect = OpenAlexError("匿名检索已限流（429）")
        self.api.batch.return_value = [work("W2", "A workbook on agricultural science")]
        self.api.citing.return_value = [work("W3", "A field survey", refs=["W8", "W9"])]
        result = self.discover()
        self.assertIn("429", str(result["warnings"]))
        items = {c["id"]: kinds(c) for c in result["candidates"]}
        self.assertEqual(items["W2"], {("a", "reference")})
        self.assertEqual(items["W3"], {("a", "cited"), ("a", "shared")})

    def test_several_seeds_cited_by_same_new_paper_keep_both_links(self):
        self.local.append(seed("b", "Soil composition in northern farmland", "10.1234/soil"))
        self.api.work.side_effect = {"10.1234/tree": work("W1", self.local[0]["title"]),
                                     "10.1234/soil": work("W2", self.local[1]["title"])}.get
        # OpenAlex can truncate referenced_works, while filter=cites confirms both links.
        self.api.citing.return_value = [work("W3", "A field survey")]
        items = self.discover()["candidates"]
        self.assertEqual(len(items), 1)
        self.assertEqual(kinds(items[0]), {("a", "cited"), ("b", "cited")})

    def test_excludes_library_seed_and_duplicate_title_or_doi(self):
        self.library.append(seed("other", "Catalog of native herbs", "10.1234/other"))
        self.api.work.return_value = work("W1", self.local[0]["title"], refs=["W2", "W3", "W4", "W5"])
        self.api.batch.return_value = [
            work("W2", "Already available locally", "10.1234/OTHER"),
            work("W3", "New catalog of medicinal plants", "10.1234/herbs"),
            work("W4", "Revised catalog", "10.1234/HERBS"),
            work("W5", "New catalog of medicinal plants"),
        ]
        self.api.search.return_value = [work("W1", self.local[0]["title"])]
        items = self.discover()["candidates"]
        self.assertEqual([c["id"] for c in items], ["W3"])

    def test_manual_lookup_does_not_search_or_expand_until_confirmation(self):
        for value in ("https://example.org/W2", "W2|W3", "not a DOI", "10.1234/test?api_key=x"):
            with self.assertRaises(HTTPException):
                lookup_paper(LookupRequest(identifier=value), self.api)
        self.assertFalse(self.api.method_calls)
        self.api.work.return_value = work("W2", self.local[0]["title"])
        for value, canonical in (("https://openalex.org/W2", "W2"), ("w2", "W2"),
                                 ("https://doi.org/10.1234/TREE", "10.1234/tree")):
            result = lookup_paper(LookupRequest(identifier=value), self.api)
            self.api.work.assert_called_with(canonical)
            self.assertEqual(result["id"], "W2")
        self.api.search.assert_not_called()
        self.api.citing.assert_not_called()
        self.load.assert_not_called()

    def test_ambiguous_titles_offer_manual_confirmation_before_expanding(self):
        self.local[0]["doi"] = ""
        title = self.local[0]["title"]
        self.api.title.return_value = [work("W1", title), work("W2", title)]
        result = self.discover()
        group = result["seeds"][0]
        self.assertIsNone(group["work_id"])
        self.assertEqual({c["id"] for c in group["choices"]}, {"W1", "W2"})
        self.api.citing.assert_not_called()
        self.api.title.reset_mock()
        self.api.work.return_value = work("W2", title)
        self.api.citing.return_value = [work("W4", "Crops in a warming climate", refs=["W2"])]
        confirmed = self.discover(confirmed={"a": "W2"})
        self.assertEqual(confirmed["seeds"][0]["work_id"], "W2")
        self.assertIn(("a", "cited"), kinds(confirmed["candidates"][0]))
        self.api.title.assert_not_called()

    def test_external_seed_expands_without_uploading_or_recommending_library_copy(self):
        self.library.extend(self.local)
        self.local.clear()
        self.api.work.return_value = work("W11", "Grassland biodiversity", refs=["W1", "W21"])
        self.api.batch.return_value = [work("W1", "Orchard pollination in alpine forests", "10.1234/tree"),
                                       work("W21", "A history of grazing")]
        result = self.discover(external_id="W11")
        self.load.assert_called_once_with(None, [])
        self.assertEqual(result["seeds"][0]["work_id"], "W11")
        self.assertEqual([c["id"] for c in result["candidates"]], ["W21"])
        self.assertEqual(kinds(result["candidates"][0]), {("W11", "reference")})

    def test_benchmark_origin_is_distinct_from_mention_or_another_release(self):
        self.local[0]["facts"] = [{"label": "BloomSet 2.0", "kind": "dataset", "role": "uses",
                                    "proof": {"excerpt": "We evaluate on BloomSet 2.0."}}]
        self.api.search.return_value = [
            work("W2", "BloomSet 2.0: a benchmark for classification"),
            work("W3", "Training classifiers on BloomSet 2.0"),
            work("W4", "BloomSet 2.1: a benchmark for classification"),
        ]
        items = {c["id"]: kinds(c) for c in self.discover()["candidates"]}
        self.assertIn(("a", "benchmark"), items["W2"])
        self.assertEqual(items["W3"], {("a", "topic")})
        self.assertNotIn("W4", items)

    def test_batch_lookup_preserves_individual_fallback_for_missing_dois(self):
        self.local[0]["references"] = [{"doi": d, "title": "", "number": i} for i,d in
                                      enumerate(["10.1234/apricot", "10.1234/plum"])]
        self.api.references.return_value = [work("W41", "Fruit research", "10.1234/apricot")]
        self.api.work.side_effect = {"10.1234/plum": work("W42", "Spring", "10.1234/plum")}.get
        self.assertEqual({c["id"] for c in self.discover()["candidates"]}, {"W41", "W42"})
        self.assertEqual({c.args[0] for c in self.api.work.call_args_list}, {"10.1234/tree", "10.1234/plum"})

    def test_changed_paper_version_requires_new_preview(self):
        plan = preview(None, ExpandRequest(document_ids=["a"]))
        self.local[0]["version_id"] = "changed"
        with self.assertRaises(HTTPException) as caught:
            self.discover(plan_token=plan["token"])
        self.assertEqual(caught.exception.status_code, 409)
        self.assertFalse(self.api.method_calls)

    def test_ambiguous_and_doi_conflicting_titles_do_not_prove_a_citation(self):
        from graph_ranking import _ref_for
        title = "Long-term evidence on upland forest fires"
        reference = {"title": title, "doi": "10.7777/first"}
        other = {"title": title, "doi": "10.7777/second"}
        self.assertIsNone(_ref_for({"references": [reference]}, other))
        refs = {"references": [reference, other]}
        self.assertIsNone(_ref_for(refs, {"title": title}))
        self.assertIs(_ref_for(refs, other), other)

    def test_invalid_requests_and_missing_local_seed_never_contact_network(self):
        bad = [{}, {"document_ids": ["a", "a"]}, {"document_ids": [""]},
               {"document_ids": list("abcdefg")}, {"external_id": "https://example.org/other"},
               {"document_ids": ["a"], "external_id": "W2"},
               {"document_ids": ["a"], "confirmed": {"b": "W3"}},
               {"document_ids": ["a"], "confirmed": {"a": "W3|W4"}},
               {"document_ids": ["a"], "limit": 0}, {"document_ids": ["a"], "query": "x" * 141}]
        for options in bad:
            with self.subTest(options=options), self.assertRaises(ValidationError):
                ExpandRequest(**options)
        self.local.clear()
        with self.assertRaises(HTTPException) as caught:
            self.discover(document_ids=["missing"])
        self.assertEqual(caught.exception.status_code, 409)
        self.assertFalse(self.api.method_calls)
