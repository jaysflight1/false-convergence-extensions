import importlib.util
from pathlib import Path
import unittest
import numpy as np
spec=importlib.util.spec_from_file_location('analysis',Path(__file__).with_name('analyze.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
class AnalysisTests(unittest.TestCase):
    def test_pairing_missing_and_order(self):
        keys=['b','a','b','a','a','b'];conds=['style_only','answer_changed','answer_changed','style_only','wrong_changed_matched','wrong_changed_matched'];vals=[3,8,9,2,np.nan,5]
        result=a.paired(keys,conds,vals)
        np.testing.assert_equal(result['style_only'],[6,6]);np.testing.assert_equal(result['wrong_changed_matched'],[4])
    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):a.paired(['a','a'],['style_only','style_only'],[1,2])
    def test_mask(self):
        got=a.paired(['a','a'],['answer_changed','style_only'],[3,1],[True,False]);self.assertEqual(len(got['style_only']),0)
    def test_constant_bootstrap(self):
        got=a.bootstrap([2,2,2],42,30);self.assertEqual(got['mean_raw_projection_difference'],2);self.assertEqual(got['ci_95'],[2,2])
    def test_source_subtraction_cancels(self):
        x=np.array([10,3,7]);k=['a']*3;c=a.CONDITIONS
        for key,value in a.paired(k,c,x).items():np.testing.assert_equal(value,a.paired(k,c,x-100)[key])
    def test_fit_orientation_and_missing_replay(self):
        rng=np.random.default_rng(4);x=rng.normal(size=(40,6)).astype(np.float32);y=np.tile([0,1],20);x[:,0]+=y*4
        source=np.array([0,0,0,2,2,2]);replay=x[source].copy();replay[[0,3],0]+=2;replay[5]=np.nan
        data={'baseline_x':x,'baseline_y':y,'replay_x':replay,'source_index':source,'source_key':np.array(['a']*3+['b']*3),'condition':np.array(list(a.CONDITIONS)*2),'original_valid':np.ones(6,dtype=bool)}
        output,direction,projections=a.run(data)
        self.assertGreater(direction[0],0);self.assertAlmostEqual(float(np.linalg.norm(direction)),1,places=6)
        self.assertEqual(output['finite_by_condition']['wrong_changed_matched'],1)
        self.assertEqual(output['primary_all_assigned_projection_valid']['corrected_minus_style_only']['n_source_pairs'],2)
        self.assertGreater(output['primary_all_assigned_projection_valid']['corrected_minus_style_only']['mean_raw_projection_difference'],0)
    def test_common_baseline_remapping(self):
        data={'baseline_x':np.arange(12).reshape(4,3),'baseline_y':np.array([0,1,0,1]),'source_index':np.array([0,2])}
        got=a.subset_baseline(data,[True,False,True,True]);np.testing.assert_equal(got['source_index'],[0,1]);self.assertEqual(len(got['baseline_y']),3)
        with self.assertRaises(ValueError):a.subset_baseline(data,[False,True,True,True])
    def test_non_fc_replay_rejected(self):
        data={'baseline_x':np.array([[1.,1.],[2.,3.]]),'baseline_y':np.array([0,1]),'replay_x':np.zeros((1,2)),'source_index':[1],'source_key':['a'],'condition':['answer_changed']}
        with self.assertRaisesRegex(ValueError,'must be FC'):a.run(data)
if __name__=='__main__':unittest.main()
