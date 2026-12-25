import unittest

from graph_ranking import _is_origin, _label_in


class OriginTest(unittest.TestCase):
    def test_declarations_in_candidate_abstracts(self):
        method = {
            "title": "Token-Level Contrastive Learning with Modality-Aware Prompting for Multimodal Intent Recognition",
            "abstract": "In this paper, we introduce a token-level contrastive learning method with "
                        "modality-aware prompting (TCL-MAP) to address the above challenges.",
        }
        benchmark = {
            "title": "MIntRec2.0: A Large-scale Benchmark Dataset for Multimodal Intent Recognition "
                     "and Out-of-scope Detection in Conversations",
            "abstract": "We introduce MIntRec2.0, a large-scale benchmark dataset for multimodal "
                        "intent recognition in multi-party conversations.",
        }
        self.assertTrue(_is_origin(method, "TCL-MAP", False))
        self.assertFalse(_is_origin(method, "TCL-MAP", True))
        self.assertTrue(_is_origin({"title": benchmark["title"]}, "MIntRec 2.0", True))
        self.assertTrue(_is_origin({"abstract": benchmark["abstract"]}, "MIntRec 2.0", True))
        self.assertFalse(_is_origin(benchmark, "MIntRec", True))

    def test_evaluation_and_comparison_do_not_identify_origins(self):
        paper = {"title": "Performance on the CoastalBench dataset",
                 "abstract": "We propose RiverNet and compare with BayNet on the CoastalBench dataset."}
        self.assertTrue(_is_origin(paper, "RiverNet", False))
        self.assertFalse(_is_origin(paper, "BayNet", False))
        self.assertFalse(_is_origin(paper, "CoastalBench", True))
        for phrase in ("We present results using CoastalBench, a benchmark dataset.",
                       "We evaluate models on CoastalBench.",
                       "We release a new dataset based on CoastalBench.",
                       "We propose a new method. It was evaluated on CoastalBench.",
                       "We do not release CoastalBench, a new dataset.",
                       "本文提出一种模型，并在 CoastalBench 数据集上评估。"):
            with self.subTest(phrase=phrase):
                self.assertFalse(_is_origin({"title": "CoastalBench: A Study of Model Bias",
                                             "abstract": phrase}, "CoastalBench", True))

    def test_direct_names_and_alternative_language(self):
        self.assertTrue(_is_origin({"abstract": "We release a dataset called Lake-XL."}, "Lake-XL", True))
        self.assertTrue(_is_origin({"abstract": "本文发布了蓝湾数据集。"}, "蓝湾数据集", True))
        self.assertTrue(_is_origin({"abstract": "本文提出了星河网络。"}, "星河网络", False))
        self.assertFalse(_is_origin({"abstract": "我们提出星河网络并与蓝湾网络对比。"}, "蓝湾网络", False))

    def test_distinct_versions_and_compounds(self):
        for variant in ("RainBase2.0", "RainBase 2.0", "RainBase ２.０"):
            self.assertTrue(_label_in(variant, "RainBase2.0"))
            self.assertTrue(_label_in(variant, "RainBase 2.0"))
            self.assertFalse(_label_in(variant, "RainBase"))
        for variant in ("RainBase 2.1", "RainBase 2.0-OOD", "RainBase2.0.1", "RainBase20", "Super-RainBase2.0"):
            self.assertFalse(_label_in(variant, "RainBase 2.0"))
        self.assertTrue(_label_in("We test SHORE‑XL.", "Shore-XL"))
        self.assertFalse(_label_in("SHORE-XL", "SHORE"))
