import sys
import unittest
from src.iclr_reasoning_analysis import bounded, report


class ReportingTests(unittest.TestCase):
    def test_bounded_command_is_fixed(self):
        self.assertEqual(bounded.command('evaluation'), [sys.executable, '-m', 'src.iclr_reasoning_analysis.evaluation'])
        self.assertEqual(bounded.command('verify'), [sys.executable, '-m', 'src.iclr_reasoning_analysis.verify'])
        with self.assertRaises(ValueError):
            bounded.command('anything-else')

    def test_reporting_preserves_negative_and_uncertain_outcomes(self):
        for low, high, phrase in [(.01, .03, 'adds predictive information'),
                                  (-.03, -.01, 'performs worse'), (-.02, .02, 'includes zero')]:
            aggregate = {'results': {'macro_mean_fold_auroc': {k: .7 for k in report.LABELS},
                                     'fold_aurocs': {k: [.7] * 5 for k in report.LABELS},
                                     'contrasts': {k: {'estimate': (low + high) / 2, 'ci_low': low, 'ci_high': high}
                                                   for k in report.CONTRAST_LABELS}},
                         'collector_summary': {'model_config': {'model': 'synthetic', 'reasoning': 'medium',
                                                                'max_output_tokens': 4096},
                                               'failure_attempt_count': 1, 'retry_attempt_count': 1, 'incomplete_count': 0}}
            verification = {'max_metric_error': 0., 'max_direct_refit_prediction_error': 0.,
                            'historical_terminal_max_fold_auc_error': 0.}
            text = report.format_report(aggregate, verification)
            self.assertIn(phrase, text)
            self.assertIn('1,436', text)
            self.assertIn('1,432', text)
            self.assertNotIn('author review', text)
            self.assertNotIn('not an insertion', text)
            self.assertNotIn('Overleaf', text)
            self.assertNotIn('**Methods:**', text)
            self.assertIn('## All prespecified contrasts', text)

    def test_reporting_discloses_postcollection_completion_amendment(self):
        aggregate = {'results': {'macro_mean_fold_auroc': {k: .7 for k in report.LABELS},
                                 'fold_aurocs': {k: [.7] * 5 for k in report.LABELS},
                                 'contrasts': {k: {'estimate': .0, 'ci_low': -.01, 'ci_high': .01}
                                               for k in report.CONTRAST_LABELS}},
                     'collector_summary': {'model_config': {'model': 'synthetic', 'reasoning': {'effort': 'medium'},
                                                            'max_output_tokens': 4096, 'retry_max_output_tokens': 8192},
                                           'failure_attempt_count': 1, 'retry_attempt_count': 1, 'incomplete_count': 0,
                                           'completion_amendment': {'extra_max_output_tokens': 32768,
                                                                    'completed_before_amendment': 890,
                                                                    'amended_case_count': 1}}}
        verification = {'max_metric_error': 0., 'max_direct_refit_prediction_error': 0.,
                        'historical_terminal_max_fold_auc_error': 0.}
        text = report.format_report(aggregate, verification)
        self.assertIn('32,768', text)
        self.assertIn('890 of 1,436', text)
        self.assertIn('before any scientific comparison', text)
        self.assertIn('variable output-budget', text)
        self.assertNotIn('inference settings were fixed before collection', text)


if __name__ == '__main__':
    unittest.main()
