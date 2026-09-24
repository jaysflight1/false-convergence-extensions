import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.iclr_reasoning_analysis import evaluation as ev
from src.iclr_semantic import evaluation as base
from src.iclr_cpu.splits import nested_splits


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(971)
        self.n = 100
        self.y = np.tile([0, 1], self.n // 2)
        self.groups = np.array([f'g{i:03d}' for i in range(self.n)])
        self.x = rng.normal(size=(self.n, 5)) + self.y[:, None] * .3
        self.p = rng.uniform(.05, .95, self.n)
        self.splits = nested_splits(self.y, self.groups)

    def test_probability_endpoints_are_finite_after_logit(self):
        values = ev.logits(np.array([0., .5, 1.]))
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(values[1], 0.)
        self.assertAlmostEqual(values[0], -values[2], places=8)

    def test_invalid_probability_values_fail(self):
        for bad in ([np.nan], [np.inf], [-.01], [1.01], [True], ['.5']):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ev.validate_probabilities(np.array(bad), 1)

    def test_probability_dimension_fails(self):
        with self.assertRaises(ValueError):
            ev.validate_probabilities(np.array([[.5]]), 1)

    def test_normalization_uses_fit_only(self):
        x = np.array([1., 3., 100.])
        self.assertEqual(ev.normalized_fixed_scores(x, [0, 1], [2])[0], 98.)
        with self.assertRaises(ValueError):
            ev.normalized_fixed_scores(x, [0, 1], [1, 2])

    def test_constant_verifier_is_supported(self):
        result, _, _ = ev.fit_outer_fold(np.full(self.n, .5), self.y, self.splits[0],
                                        lambda _: self.x, 0, [0] * 4, 0)
        self.assertTrue(all(np.isfinite(x).all() for x in result.values()))

    def test_outer_labels_cannot_change_any_prediction(self):
        split = self.splits[0]
        args = (split, lambda _: self.x, 0, [0] * 4, 0)
        first, _, _ = ev.fit_outer_fold(self.p, self.y, *args)
        changed = self.y.copy()
        changed[split['test_idx']] = 1 - changed[split['test_idx']]
        second, _, _ = ev.fit_outer_fold(self.p, changed, *args)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])

    def test_terminal_fit_never_uses_outer_test_cases(self):
        split = self.splits[0]
        original = base.terminal_scores
        with patch.object(base, 'terminal_scores', wraps=original) as wrapped:
            ev.fit_outer_fold(self.p, self.y, split, lambda _: self.x, 0, [0] * 4, 0)
        self.assertEqual(wrapped.call_count, 6)
        for call in wrapped.call_args_list:
            fit, valid = call.args[2], call.args[3]
            self.assertFalse(set(fit) & set(split['test_idx']))
            self.assertFalse(set(fit) & set(valid))

    def test_repeated_crossfit_coverage_fails(self):
        split = dict(self.splits[0])
        split['inner_splits'] = [split['inner_splits'][0]] * 4
        with self.assertRaises(ValueError):
            ev.fit_outer_fold(self.p, self.y, split, lambda _: self.x, 0, [0] * 4, 0)

    def test_fold_evidence_has_only_required_private_fields(self):
        result, decision, evidence = ev.fit_outer_fold(self.p, self.y, self.splits[0], lambda _: self.x, 0, [0] * 4, 0)
        self.assertEqual(set(result), set(ev.NAMES))
        self.assertEqual(evidence['crossfit_terminal'].shape, self.splits[0]['train_idx'].shape)
        self.assertEqual(len(decision['meta']['verifier_terminal_stack']['coef'][0]), 2)

    def test_identical_systems_have_zero_bootstrap_difference(self):
        folds = np.arange(self.n) % 5
        preds = {name: self.p.copy() for name in ev.NAMES}
        result = ev.metrics(self.y, preds, folds, draws=10)
        for value in result['contrasts'].values():
            self.assertEqual(value['estimate'], 0)
            self.assertEqual(value['ci_low'], 0)
            self.assertEqual(value['ci_high'], 0)

    def test_missing_system_fails(self):
        with self.assertRaises(ValueError):
            ev.metrics(self.y, {'verifier': self.p}, np.arange(self.n) % 5, draws=2)


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ids = np.array(['a', 'b'])
        self.rows = [{'run_id': 'r1'}, {'run_id': 'r2'}]
        self.mapping = self.root / 'mapping.json'
        self.mapping.write_text(json.dumps({'rows': [{'run_id': r['run_id'], 'transport_id': i}
                                                    for r, i in zip(self.rows, self.ids)]}))
        self.inputs = self.root / 'inputs.jsonl'
        self.inputs.write_text('synthetic-only\n')
        self.scorefile = self.root / 'verifier_scores.npz'
        np.savez(self.scorefile, transport_ids=self.ids, probabilities=[.1, .8])
        self.manifest = {'status': 'complete', 'n': 2, 'incomplete_count': 0,
                         'scores_sha256': base.file_hash(self.scorefile),
                         'mapping_sha256': base.file_hash(self.mapping),
                         'input_sha256': base.file_hash(self.inputs),
                         'model_config': {'model': 'synthetic', 'reasoning': 'medium',
                                          'max_output_tokens': 4096, 'prompt_sha256': 'hash'},
                         'failures': 0, 'retries': 0, 'usage': {}}
        self.write()

    def write(self):
        (self.root / 'manifest.json').write_text(json.dumps(self.manifest))

    def validate(self):
        return ev.validate_collection(self.root, self.mapping, self.inputs, self.rows)

    def test_valid_exact_collection(self):
        p, ids, _ = self.validate()
        np.testing.assert_array_equal(p, [.1, .8])
        np.testing.assert_array_equal(ids, self.ids)

    def test_incomplete_collection_rejected(self):
        self.manifest['incomplete_count'] = 1
        self.write()
        with self.assertRaises(ValueError):
            self.validate()

    def test_reordered_ids_rejected_even_with_matching_digest(self):
        np.savez(self.scorefile, transport_ids=self.ids[::-1], probabilities=[.1, .8])
        self.manifest['scores_sha256'] = base.file_hash(self.scorefile)
        self.write()
        with self.assertRaises(ValueError):
            self.validate()

    def test_tampered_input_binding_rejected(self):
        self.inputs.write_text('changed\n')
        with self.assertRaises(ValueError):
            self.validate()

    def test_probability_missing_case_rejected(self):
        np.savez(self.scorefile, transport_ids=self.ids, probabilities=[.1])
        self.manifest['scores_sha256'] = base.file_hash(self.scorefile)
        self.write()
        with self.assertRaises(ValueError):
            self.validate()


if __name__ == '__main__':
    unittest.main()
