import unittest
import numpy as np
from scripts.reproduce_verifier import evaluate
from src.iclr_reasoning_analysis import evaluation as ev
from src.iclr_cpu.splits import nested_splits

class ReleaseReproductionTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(532)
        self.y=np.tile([0,1],50);self.p=rng.uniform(.05,.95,100)
        self.x=rng.normal(size=(100,6));self.splits=nested_splits(self.y,np.arange(100))
        self.folds=np.full(100,-1);self.original=np.zeros(100)
        for f,s in enumerate(self.splits):
            self.folds[s['test_idx']]=f
            v,_,_=ev.fit_outer_fold(self.p,self.y,s,lambda _:self.x,0,[0]*4,f)
            self.original[s['test_idx']]=v['terminal']
    def test_offline_release_uses_original_fitting_and_metrics(self):
        p,d,r,e=evaluate(self.y,self.p,self.splits,self.folds,lambda _:self.x,[0]*5,[[0]*4]*5,self.original,draws=10)
        np.testing.assert_allclose(p['terminal'],self.original,rtol=0,atol=1e-12)
        self.assertEqual(e,0);self.assertEqual(len(d),5)
        self.assertEqual(r,ev.metrics(self.y,p,self.folds,draws=10))
    def test_wrong_historical_comparator_rejected(self):
        with self.assertRaisesRegex(ValueError,'reproduction'):
            evaluate(self.y,self.p,self.splits,self.folds,lambda _:self.x,[0]*5,[[0]*4]*5,-self.original,draws=10)
