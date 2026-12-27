from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import benchmark_t3_suite as suite


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.cases = [dict(id=1, question="Q", first=["A","B"], gold="original")]
        self.seeds = {"1":dict(payload=dict(question="Q"), offsets={"E1.1":("E1",0,5)})}
        manifest = dict(snapshot="snap",model=suite.FLASH[0],
                        cases=suite.freeze(self.folder/"cases.json", self.cases),
                        inputs=suite.freeze(self.folder/"inputs.json",
                                            dict(prompt="archived",records=self.seeds)))
        digest = suite.freeze(self.folder/"manifest.json", manifest)
        pin = patch.object(suite,"BASELINE_SHA",digest)
        pin.start()
        self.addCleanup(pin.stop)

    def replay(self):
        return suite.replay_inputs(self.folder,self.cases,"snap",self.seeds)

    def test_uses_archived_wire_input_allowing_reviewer_errata(self):
        self.cases[0]["gold"] = "corrected"
        result = self.replay()
        self.assertIsInstance(result["1"]["offsets"]["E1.1"],list)
        self.assertEqual(suite.compact(result),suite.compact(self.seeds))

    def test_rejects_changed_block_order(self):
        self.cases[0]["first"].reverse()
        with self.assertRaisesRegex(ValueError,"selection changed"):
            self.replay()

    def test_rejects_changed_offsets_even_if_question_unchanged(self):
        self.seeds["1"]["offsets"]["E1.1"] = ("E1",0,6)
        with self.assertRaisesRegex(ValueError,"seed or record order"):
            self.replay()

    def test_rejects_altered_inputs(self):
        (self.folder/"inputs.json").write_text("{}",encoding="utf8")
        with self.assertRaisesRegex(ValueError,"Modified baseline inputs"):
            self.replay()

    def test_rejects_snapshot_or_model_drift(self):
        with self.assertRaisesRegex(ValueError,"snapshot or model"):
            suite.replay_inputs(self.folder,self.cases,"other",self.seeds)
        with patch.object(suite,"FLASH",("other",)):
            with self.assertRaisesRegex(ValueError,"snapshot or model"):
                self.replay()

    def test_resume_skips_completed_and_rejects_ambiguous_log(self):
        self.assertEqual(suite.pending_ids(self.folder,self.seeds),[1])
        (self.folder/"q01.jsonl").write_text("{}",encoding="utf8")
        with self.assertRaisesRegex(ValueError,"Interrupted case"):
            suite.pending_ids(self.folder,self.seeds)
        suite.freeze(self.folder/"q01.json",dict(id=1,model=suite.FLASH[0],
                     prompt=suite.PROMPT,question="Q",steps=[dict(termination="stop")]))
        self.assertEqual(suite.pending_ids(self.folder,self.seeds),[])


if __name__ == "__main__":
    unittest.main()
