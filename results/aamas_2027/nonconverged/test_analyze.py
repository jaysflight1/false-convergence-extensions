import importlib.util, unittest
from pathlib import Path
import numpy as np
s=importlib.util.spec_from_file_location('analysis',Path(__file__).with_name('analyze.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Tests(unittest.TestCase):
 def test_groups_never_cross_partitions(self):
  groups=np.repeat(np.arange(100),2);y=np.tile([0,1],100)
  for s in m.nested_splits(y,groups):
   self.assertFalse(set(groups[s['train']])&set(groups[s['test']]))
   for fit,valid in s['inner']:
    self.assertFalse(set(groups[fit])&set(groups[valid]))
    self.assertTrue(set(fit)|set(valid)<=set(s['train']))
 def test_class_missing_fails(self):
  with self.assertRaises(ValueError):m.nested_splits(np.zeros(40),np.arange(40))
 def test_selection_honors_tie_order(self):
  rows=[{'layer':7,'mean_balanced_accuracy':.6,'mean_auroc':.7},{'layer':3,'mean_balanced_accuracy':.6,'mean_auroc':.7},{'layer':4,'mean_balanced_accuracy':.5,'mean_auroc':.9}]
  self.assertEqual(m.choose_layer(rows),3)
 def test_bootstrap_grouped_perfect_ranker(self):
  y=np.tile([0,1],50);g=np.arange(100);f=np.repeat(np.arange(5),20)
  result,draws=m.bootstrap(y,y.astype(float),f,g,attempts=25)
  np.testing.assert_allclose(draws,1);self.assertEqual(result['valid_draws'],25)
 def test_outer_labels_cannot_change_inner_selection_inputs(self):
  y=np.tile([0,1],100);g=np.arange(200);s=m.nested_splits(y,g)[0]
  altered=y.copy();altered[s['test']]=1-altered[s['test']]
  for fit,valid in s['inner']:
   np.testing.assert_array_equal(y[fit],altered[fit]);np.testing.assert_array_equal(y[valid],altered[valid])
if __name__=='__main__':unittest.main()
