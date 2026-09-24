"""Regression checks for publication-only report and provenance adaptations."""
import copy
import json
from pathlib import Path
import unittest
from scripts.verify_iclr_release import canonical_sha, numeric_leaves, validate_publication_payload, without_paths
from src.probing.fully_nested_probe_selection import render_real_report

ROOT = Path(__file__).resolve().parents[2]

class PublicationTests(unittest.TestCase):
    def test_real_report_does_not_imply_a_separately_completed_null(self):
        summary = json.loads((ROOT/'results/iab_2026/gemma/fully_nested_selection/summary.json').read_text())
        # Synthetic display-only compute fields omitted from the released summary.
        summary['compute'] = {'resource_monitor': {'peak_rss_gib': 0, 'mean_cpu_percent': 0}, 'system': {'n_jobs': 1}}
        text = render_real_report(summary)
        self.assertIn('## Method summary', text)
        self.assertIn('A separate full-procedure permutation analysis is required', text)
        self.assertNotIn('Selection-aware significance is reported', text)
        self.assertIn('0.702', text)
        self.assertIn('Data-leakage safeguards', text)

    def test_publication_validation_rejects_changed_results(self):
        value = {'protocol': {'context': 'Publication note'}, 'results': {'auroc': 0.75, 'n': 12}}
        fields = [['protocol', 'context']]
        record = {'changed_json_paths': fields,
                  'unchanged_json_payload_sha256': canonical_sha(without_paths(value, fields)),
                  'numeric_leaves_sha256': canonical_sha(numeric_leaves(value))}
        validate_publication_payload(value, record)
        changed = copy.deepcopy(value)
        changed['results']['auroc'] = 0.76
        with self.assertRaisesRegex(ValueError, 'scientific payload'):
            validate_publication_payload(changed, record)

    def test_historical_verification_receipt_still_identifies_original_aggregate(self):
        records = json.loads((ROOT/'results/iclr_2027/PUBLICATION_TRANSFORMATIONS.json').read_text())['files']
        record = next(x for x in records if x['file'].endswith('aggregate_results.json'))
        receipt = json.loads((ROOT/'experiments/iclr_2027_reasoning_verifier_analysis/VERIFICATION_SUMMARY.json').read_text())
        self.assertEqual(receipt['aggregate_sha256'], record['historical_source_sha256'])
        self.assertNotEqual(receipt['aggregate_sha256'], record['publication_sha256'])

if __name__ == '__main__':
    unittest.main()
