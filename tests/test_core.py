import unittest
import tempfile
from pathlib import Path
from turntaking.metrics import evaluate,select_threshold
from turntaking.policy import TurnPolicy
from turntaking.data import read_manifest,write_manifest

class CoreTests(unittest.TestCase):
    def test_metrics(self):
        result=evaluate([0,0,1,1],[.1,.7,.6,.9])
        self.assertEqual(result["confusion_matrix"],[[1,1],[0,2]])
        self.assertEqual(result["false_positive_rate"],.5)
    def test_threshold(self):
        policy=select_threshold([0,0,1,1],[.1,.7,.6,.9],0)
        self.assertEqual(policy["dev_fpr"],0)
        self.assertEqual(policy["dev_recall"],.5)
    def test_abstain(self):
        p=select_threshold([0,1],[1.,0.],0)
        self.assertEqual(evaluate([0,1],[1.,0.],p["threshold"])["false_positive_rate"],0)
    def test_confirmation_and_reset(self):
        p=TurnPolicy(.9,2,min_context=1)
        self.assertEqual(p.update(.99,.5),"HOLD")
        self.assertEqual(p.update(.99,1),"HOLD")
        self.assertEqual(p.update(.1,1.2),"HOLD")
        self.assertEqual(p.update(.99,1.4),"HOLD")
        self.assertEqual(p.update(.99,1.6),"YIELD")
        self.assertEqual(p.update(None,1.8),"TURN_ENDED")
        p.reset(); self.assertEqual(p.update(.99,2),"HOLD")
    def test_vad_gate(self):
        p=TurnPolicy(.8,2,1,.4)
        self.assertEqual(p.update(None,2,False,False,.9),"HOLD")
        self.assertEqual(p.update(.9,2.2,True,False,.5),"HOLD")
        self.assertEqual(p.update(None,2.4,True,True,0),"HOLD")
        self.assertEqual(p.update(.9,3,True,False,.5),"HOLD")
        self.assertEqual(p.update(.9,3.2,True,False,.7),"YIELD")
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"manifest.jsonl"; r={"utterance_id":"a","label":0}
            write_manifest(p,[r]); self.assertEqual(read_manifest(p),[r])
            write_manifest(p,[r,r])
            with self.assertRaises(ValueError): read_manifest(p)

if __name__=="__main__": unittest.main()
