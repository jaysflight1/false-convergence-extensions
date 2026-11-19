import unittest
import numpy as np
from src.iclr_cpu.splits import grouped, nested_splits


class SplitTests(unittest.TestCase):
    def test_no_group_leakage_all_depths(self):
        groups = np.repeat(np.arange(30), 2)
        y = np.tile([0, 1], 30)
        outer = nested_splits(y, groups)
        seen = []
        for split in outer:
            train, test = split["train_idx"], split["test_idx"]
            seen.extend(test)
            self.assertFalse(set(groups[train]) & set(groups[test]))
            for fit, validation in split["inner_splits"]:
                self.assertTrue(set(fit) | set(validation) <= set(train))
                self.assertFalse(set(groups[fit]) & set(groups[validation]))
                for subfit, subvalidation in grouped(fit, groups, 4):
                    self.assertFalse(set(groups[subfit]) & set(groups[validation]))
                    self.assertFalse(set(groups[subvalidation]) & set(groups[validation]))
        np.testing.assert_array_equal(sorted(seen), np.arange(len(y)))

    def test_known_singleton_tie_order(self):
        groups = np.arange(10)
        tests = [test.tolist() for _, test in grouped(np.arange(10), groups, 5)]
        self.assertEqual(tests, [[4,9],[3,8],[2,7],[1,6],[0,5]])
