import unittest
from unittest.mock import patch
import numpy as np
from src.iclr_cpu.temporal import fit_scores, score_candidate, model
from src.iclr_cpu.splits import nested_splits, grouped
from src.iclr_cpu import recover


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(22)
        self.x=self.rng.normal(size=(120,8))
        self.y=np.tile([0,1],60)
        self.groups=np.repeat(np.arange(60),2)

    def test_outer_labels_do_not_change_selection(self):
        split=nested_splits(self.y,self.groups)[0]
        before=score_candidate(self.x,self.y,[split],0)
        altered=self.y.copy();altered[split['test_idx']]=1-altered[split['test_idx']]
        after=score_candidate(self.x,altered,[split],0)
        self.assertEqual(before,after)

    def test_stack_validation_labels_do_not_change_layer_search(self):
        split=nested_splits(self.y,self.groups)[0]
        fit,valid=split['inner_splits'][0]
        sub=[{'inner_splits':grouped(fit,self.groups,4)}]
        altered=self.y.copy();altered[valid]=1-altered[valid]
        self.assertEqual(score_candidate(self.x,self.y,sub,0),score_candidate(self.x,altered,sub,0))

    def test_score_normalization_uses_fitting_rows_only(self):
        train=np.arange(90);test=np.arange(90,120)
        actual=fit_scores(self.x,self.y,train,test,normalize=True)
        clf=model();clf.fit(self.x[train],self.y[train])
        tr=clf.decision_function(self.x[train]);te=clf.decision_function(self.x[test])
        np.testing.assert_allclose(actual,(te-tr.mean())/tr.std())
        shifted=self.x.copy();shifted[test]+=100
        shifted_scores=fit_scores(shifted,self.y,train,test,normalize=True)
        np.testing.assert_allclose(shifted_scores,(clf.decision_function(shifted[test])-tr.mean())/tr.std())

    # Transport deadline/disk tests are omitted with the private recovery transport.
