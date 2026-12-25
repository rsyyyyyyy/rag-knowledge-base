import json
import sqlite3
from unittest import TestCase

from graph_entities import extract_entities


class GraphMethodsTest(TestCase):
    def methods(self, *chunks):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE indexed_chunks(id TEXT, generation TEXT, content TEXT, metadata TEXT)")
        for i, item in enumerate(chunks):
            text, version, generation = item if isinstance(item, tuple) else (item, "v2", "current")
            meta = json.dumps({"version_id": version, "page_index": i})
            db.execute("INSERT INTO indexed_chunks VALUES (?,?,?,?)", (str(i), generation, text, meta))
        nodes, links = extract_entities(db, [{"id": "doc", "filename": "sample.pdf"}],
                                        {"doc": ("v2", "current")})
        names = {n["id"]: n["label"] for n in nodes if n["kind"] == "method"}
        return {names[e["target"]]: e for e in links if e["target"] in names}

    def test_unseen_english_methods_keep_individual_roles_and_sources(self):
        found = self.methods("We propose ArborNet for event prediction.",
                             "We adopt QuartzFlow as our encoder.",
                             "We compare against River-XL.")
        for page, (name, kind) in enumerate([("ArborNet", "uses"), ("QuartzFlow", "uses"),
                                             ("River-XL", "compares")]):
            self.assertEqual(found[name]["kind"], kind)
            self.assertEqual(found[name]["proof"]["page_index"], page)
            self.assertIn(name, found[name]["proof"]["excerpt"])

    def test_chinese_context_accepts_acronyms_and_named_components(self):
        found = self.methods("本文提出星形路由网络（SRN），用于流量预测。", "我们采用 CedarMix 提取时序特征。")
        self.assertEqual(found["SRN"]["kind"], "uses")
        self.assertEqual(found["CedarMix"]["kind"], "uses")

    def test_declarations_and_abbreviations_do_not_create_name_fragments(self):
        found = self.methods("We propose a Long-range Temporal Network (LTN).",
                             "We introduce GDX to compute scores.",
                             "We introduce a new dataset (QX-7).",
                             "We adopt QuartzFlow and CedarMix for fusion.")
        self.assertEqual(set(found), {"LTN", "GDX", "QuartzFlow", "CedarMix"})
        self.assertEqual(found["LTN"]["method_role"], "proposed")
        self.assertNotIn("method_role", found["GDX"])
        self.assertEqual(found["CedarMix"]["kind"], "uses")

    def test_citations_in_numbered_baselines_do_not_leak_into_later_items(self):
        found = self.methods("Comparative baselines: (1) River-XL (Wang et al., 2019); "
                             "(2) Quartz-\nFLOW (Smith et al., 2020); (3) DeltaFuse.")
        self.assertEqual(set(found), {"River-XL", "Quartz-FLOW", "DeltaFuse"})
        self.assertTrue(all(e["kind"] == "compares" for e in found.values()))

    def test_descriptive_method_names_without_an_alias(self):
        found = self.methods("本文提出多粒度时序对齐网络。", "We use the Orion encoder for tokens.")
        self.assertEqual(found["多粒度时序对齐网络"]["method_role"], "proposed")
        self.assertEqual(found["Orion"]["kind"], "uses")

    def test_generic_terms_datasets_and_metrics_are_not_method_names(self):
        found = self.methods("We propose a new model for forecasting.",
                             "We use the AtlasBench dataset for evaluation.",
                             "We use F1 as the primary evaluation metric.", "本文提出一种新的方法。")
        self.assertFalse(found)

    def test_negative_prior_and_reference_contexts_do_not_establish_usage(self):
        found = self.methods("We did not use QuartzFlow.", "Previous work uses ArborNet.",
                             "我们未采用 CedarMix。", "References", "We propose HiddenNet for forecasting.")
        self.assertNotIn("HiddenNet", found)
        for edge in found.values():
            self.assertEqual(edge["kind"], "mentions")

    def test_many_earlier_baselines_cannot_displace_an_adopted_component(self):
        baselines = ["OakNet", "SkyNet", "CloudNet", "FernNet", "LakeNet", "PineNet",
                     "BirchNet", "DuneNet", "StoneNet", "MapleNet", "IrisNet"]
        found = self.methods(*(f"We compare against {name}." for name in baselines),
                             "We adopt QuartzFlow as our encoder.")
        self.assertEqual(found["QuartzFlow"]["kind"], "uses")
        self.assertTrue(any(found.get(name, {}).get("kind") == "compares" for name in baselines))

    def test_only_current_generation_and_matching_version_supply_evidence(self):
        found = self.methods(("We propose OakNet for ranking.", "v1", "old"),
                             ("We adopt MapleNet as our encoder.", "v1", "current"),
                             "We adopt DeltaFuse as our encoder.")
        self.assertNotIn("OakNet", found)
        self.assertNotIn("MapleNet", found)
        self.assertEqual(found["DeltaFuse"]["kind"], "uses")
        self.assertEqual(found["DeltaFuse"]["proof"]["version_id"], "v2")

    def test_hyphenated_dotted_model_preserved_without_adjective_or_figure_fragments(self):
        found = self.methods("WeutilizeCobalt-3.5-\nturboforthefirststep.",
                             "We propose a Language-Guided framework.",
                             "We compare against Fig.6.",
                             "WeproposeaTemporalCausal\nReasoningmodulethatimprovesresults.")
        self.assertEqual(set(found), {"Cobalt-3.5-turbo"})
