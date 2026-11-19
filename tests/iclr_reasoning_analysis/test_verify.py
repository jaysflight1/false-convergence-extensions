import unittest
import numpy as np
from src.iclr_cpu.splits import nested_splits
from src.iclr_reasoning_analysis import evaluation, verify


class IndependentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(751)
        self.y = np.tile([0, 1], 50)
        self.p = rng.choice(np.array([0., .05, .2, .5, .75, .9, 1.]), len(self.y))
        self.x = rng.normal(size=(len(self.y), 6)) + self.y[:, None] * .1
        self.splits = nested_splits(self.y, np.array([f'g{i:03d}' for i in range(len(self.y))]))

    def test_independent_bootstrap_matches_including_ties(self):
        predictions = {name: self.p + i * .001 * self.y for i, name in enumerate(evaluation.NAMES)}
        folds = np.arange(len(self.y)) % 5
        saved = evaluation.metrics(self.y, predictions, folds, draws=30)
        expected = verify.recompute(self.y, predictions, folds, draws=30)
        self.assertLessEqual(verify.compare_tree(saved, expected), 1e-12)

    def test_independent_refit_matches_all_scores_and_features(self):
        predictions = {name: np.full(len(self.y), np.nan) for name in evaluation.NAMES}
        choices, evidence = [], []
        for f, split in enumerate(self.splits):
            result, choice, feature = evaluation.fit_outer_fold(self.p, self.y, split, lambda _: self.x, 0, [0] * 4, f)
            choices.append(choice)
            evidence.append(feature)
            for name, values in result.items():
                predictions[name][split['test_idx']] = values
        expected, features = verify.direct_refits(self.p, self.y, self.splits, choices, lambda _: self.x)
        self.assertLessEqual(verify.compare_tree(predictions, expected, 1e-10), 1e-10)
        for recorded, direct in zip(evidence, features):
            self.assertLessEqual(verify.compare_tree(recorded, direct, 1e-10), 1e-10)

    def test_independent_checker_rejects_changed_result(self):
        with self.assertRaises(ValueError):
            verify.compare_tree({'value': .7}, {'value': .71})

    def test_independent_checker_rejects_missing_field(self):
        with self.assertRaises(ValueError):
            verify.compare_tree({}, {'value': .71})

    def test_public_summary_excludes_private_errors_and_unapproved_config(self):
        manifest = {'model_config': {'model': 'synthetic', 'reasoning': 'medium', 'max_output_tokens': 4096,
                                     'prompt_sha256': 'hash', 'secret_prompt': 'private text'},
                    'failures': [{'transport_id': 'private', 'text': 'private'}],
                    'retries': [{'transport_id': 'private'}], 'incomplete_count': 0,
                    'usage': {'input_tokens': 10, 'private_notes': 'private', 'estimated_cost_usd': .2}}
        summary = evaluation.safe_collector_summary(manifest)
        self.assertEqual(summary['failure_attempt_count'], 1)
        self.assertEqual(summary['retry_attempt_count'], 1)
        self.assertNotIn('secret_prompt', summary['model_config'])
        self.assertNotIn('private_notes', summary['usage'])


if __name__ == '__main__':
    unittest.main()
