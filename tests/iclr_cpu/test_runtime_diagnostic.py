import unittest
import numpy as np
from src.iclr_cpu.runtime_diagnostic import make_cells, cell_means
from src.iclr_cpu.verify import pairwise_auc


class RuntimeDiagnosticTests(unittest.TestCase):
    def test_between_runtime_shortcut_cannot_rank_within_runtime(self):
        y = np.array([0, 0, 0, 1, 0, 1, 1, 1] * 2)
        runtimes = np.array((['a']*4+['b']*4)*2)
        folds = np.repeat([0, 1], 8)
        scores = (runtimes == 'b').astype(float)
        self.assertGreater(pairwise_auc(y, scores), .5)
        means = cell_means(y, {'shortcut': scores}, make_cells(y, folds, runtimes))
        self.assertEqual(means['shortcut'], .5)

    def test_empty_class_cell_is_not_silently_dropped(self):
        with self.assertRaises(ValueError):
            make_cells(np.array([0, 1]), np.array([0, 0]), np.array(['a', 'b']))
