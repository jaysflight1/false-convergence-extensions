"""Publish only verified aggregate reasoning-control results; no paper edits."""
from __future__ import annotations
import json
from pathlib import Path

from src.iclr_semantic.verify_results import file_hash, require

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'local_analysis/iclr_2027_reasoning_20260924/analysis'
PUBLIC = ROOT / 'experiments/iclr_2027_reasoning_verifier_analysis'
LABELS = {'verifier': 'Reference-blind verifier (raw probability)', 'terminal': 'Terminal proposer activation',
          'verifier_only_stack': 'Matched verifier-only logistic stack',
          'verifier_terminal_stack': 'Verifier + terminal logistic stack'}
CONTRAST_LABELS = {'primary_terminal_increment': 'Primary: verifier + terminal − matched verifier-only',
                   'terminal_minus_raw_verifier': 'Terminal − raw verifier',
                   'stack_minus_terminal': 'Verifier + terminal − terminal',
                   'calibrated_minus_raw_verifier': 'Matched verifier-only − raw verifier',
                   'stack_minus_raw_verifier': 'Verifier + terminal − raw verifier'}


def format_report(aggregate, verification):
    results = aggregate['results']
    means = results['macro_mean_fold_auroc']
    primary = results['contrasts']['primary_terminal_increment']
    collector = aggregate['collector_summary']
    config = collector['model_config']
    effort = config['reasoning'].get('effort') if isinstance(config['reasoning'], dict) else config['reasoning']
    retry_note = (f" A single retry for token-limit incompleteness could use {config['retry_max_output_tokens']:,} output tokens."
                  if config.get('retry_max_output_tokens') else '')
    amendment = collector.get('completion_amendment')
    amendment_note = ''
    if amendment is not None:
        amendment_note = (
            f" A documented technical amendment added one **{amendment['extra_max_output_tokens']:,}-token** attempt only "
            'after both earlier output limits were exhausted. The amendment was made after '
            f"**{amendment['completed_before_amendment']} of 1,436 research cases** had complete outputs, "
            '**before any scientific comparison or inspection of verifier performance**. '
            'The model, prompt, probability extraction rule, scientific analysis, and total spending ceiling were unchanged. '
            f"The extra tier produced final scores for **{amendment['amended_case_count']} research cases**. "
            'Thus the collection used an explicit, variable output-budget completion policy; it should not be described as a uniform-budget verifier.')
    if primary['ci_low'] > 0:
        interpretation = ('The terminal activation score adds predictive information beyond this particular fixed reference-blind verifier. '
                          'This is an incremental prediction result, not a demonstration that the system internally reasons better, that no text method could recover the signal, or that the signal causally controls convergence.')
    elif primary['ci_high'] < 0:
        interpretation = ('The fixed combined stack performs worse than the matched verifier-only stack. This analysis does not support an incremental advantage of adding terminal activations to this verifier under the frozen fitting protocol.')
    else:
        interpretation = ('The interval for the primary increment includes zero. This analysis does not establish an activation advantage beyond this verifier; report the estimated increment and its uncertainty without treating a favorable point estimate as a confirmed improvement.')
    lines = ['# Reference-blind reasoning verifier: local evaluation', '',
             '**Status:** completed and independently verified. Paper, Overleaf, and OpenReview unchanged.', '',
             '## Cohort and scope', '',
             'The historical temporal cohort contains **1,436 unique questions: 190 true-convergence (TC) and 1,246 false-convergence (FC)**. '
             'This is the paired temporal cohort, not the 1,432-case joint-location main analysis. The five original grouped outer folds are unchanged.', '',
             f"The collector used **{config['model']}**, reasoning setting **{effort}**, with an initial **{config['max_output_tokens']:,}-token output ceiling**.{retry_note}{amendment_note} "
             'The fixed verifier saw the question and complete terminal proposer response, without reference answers, TC/FC labels, grading notes, or interaction history. '
             'The separate collector protocol documents tool availability, truncation, and exact collection settings.', '',
             f"Collection accounting: {collector['failure_attempt_count']} failed attempts, {collector['retry_attempt_count']} retries, and {collector['incomplete_count']} missing final cases. "
             'Attempt counts include the synthetic access/schema checks; the complete research cohort contains 1,436 cases. '
             'All 1,436 scores were required for the primary analysis; no failed cases were silently dropped.', '',
             '## Mean outer-fold AUROC', '', '| Predictor | Mean AUROC |', '|---|---:|']
    lines += [f'| {label} | {means[name]:.6f} |' for name, label in LABELS.items()]
    lines += ['', '## All prespecified contrasts', '', '| Contrast | Δ AUROC | Paired 95% interval |', '|---|---:|---:|']
    lines += [f"| {CONTRAST_LABELS[name]} | {value['estimate']:+.6f} | [{value['ci_low']:+.6f}, {value['ci_high']:+.6f}] |"
              for name, value in results['contrasts'].items()]
    lines += ['', interpretation, '', '## Fold results', '', '| Predictor | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |', '|---|---:|---:|---:|---:|---:|']
    lines += ['| ' + LABELS[name] + ' | ' + ' | '.join(f'{v:.6f}' for v in values) + ' |'
              for name, values in results['fold_aurocs'].items()]
    lines += ['', '## Fitting and verification', '',
              'Raw verifier probabilities were used directly for the verifier AUROC. Stack features used clipped log odds, '
              'logit(clip(p, 10^-6, 1−10^-6)), normalized using only the fitting partition. Terminal layer selection used the original '
              'verified 60-layer search caches. For meta-training, terminal scores were generated with four cross-fitting folds inside '
              'each outer training set, with another four folds for layer selection inside each base fitting partition. Final outer-fold '
              'terminal predictions were never used as meta-training data. Both matched stacks used class-balanced L2 logistic regression with C=1.', '',
              'Intervals use 2,000 paired question resamples within the fixed outer folds. They condition on the collected verifier '
              'outputs, fitted models, and selected layers; they exclude retraining, selection, and verifier-response uncertainty. '
              'Secondary intervals are descriptive and have no multiplicity adjustment.', '',
              f"Independent rank-sum AUROC/bootstrap verification maximum discrepancy: {verification['max_metric_error']:.3g}. "
              f"Direct refitting of all terminal/meta predictions maximum discrepancy: {verification['max_direct_refit_prediction_error']:.3g}. "
              f"Historical terminal-only fold AUROC reproduction discrepancy: {verification['historical_terminal_max_fold_auc_error']:.3g}.", '',
              '## Reporting limits', '',
              '- This is a new control on previously inspected data, not an independent preregistered replication.',
              '- A single verifier, prompt, completion-budget policy, and score extraction rule cannot establish an advantage over all observable-text methods.',
              '- Score calibration is learned from the same training folds; raw verifier AUROC remains visible alongside the matched calibrated comparison.',
              '- Benchmark contamination and grader imperfections remain possible; the verifier is a predictor, not a second human grading audit.',
              '- Added predictive information does not establish a causal mechanism or uniquely attribute the signal to deliberation.',
              '- All question content, candidate responses, case identifiers, labels, and individual predictions remain private.', '',
              '## Proposed wording for author review only', '',
              '**Methods:** We additionally evaluated a reference-blind reasoning verifier supplied with each question and the complete terminal proposer response. '
              'Its model and prompt were fixed before collection, and it received neither reference answers nor trajectory labels. '
              + ('Output limits followed a documented completion policy: 4,096 tokens initially, an 8,192-token retry for output-limit incompleteness, '
                 'and one 32,768-token attempt only after both limits were exhausted. The final tier was added as a technical amendment after '
                 '890 completed research cases and before inspecting predictive performance. ' if amendment is not None else '') +
              'On the same five outer folds, we compared a verifier-only logistic readout with a matched readout combining the verifier score and '
              'a terminal activation score. Terminal scores for fitting the combined readout were generated by fully nested cross-fitting.', '',
              f"**Results:** On the 1,436-question temporal cohort, the reference-blind verifier achieved mean held-out AUROC {means['verifier']:.3f}. "
              f"The matched verifier-only and verifier-plus-terminal readouts achieved {means['verifier_only_stack']:.3f} and {means['verifier_terminal_stack']:.3f}, respectively "
              f"(difference {primary['estimate']:+.3f}; paired 95% interval [{primary['ci_low']:+.3f}, {primary['ci_high']:+.3f}]).", '',
              'Wording above is a reviewable proposal, not an insertion into the manuscript. Interpret it using the sign and interval described above.', '']
    return '\n'.join(lines)


def main():
    aggregate_path = WORK / 'aggregate_results.json'
    aggregate = json.loads(aggregate_path.read_text())
    verification = json.loads((WORK / 'private/independent_verification.json').read_text())
    require(aggregate['status'] == 'complete' and verification['status'] == 'passed', 'Analysis not verified')
    require(file_hash(aggregate_path) == verification['aggregate_sha256'], 'Aggregate changed after verification')
    require(file_hash(WORK / 'private/oof_predictions.npz') == verification['predictions_sha256'], 'Predictions changed after verification')
    # Aggregate schema was deliberately restricted; no individual records are copied.
    PUBLIC.mkdir(exist_ok=True)
    (PUBLIC / 'aggregate_results.json').write_text(json.dumps(aggregate, indent=2) + '\n')
    summary = {k: v for k, v in verification.items() if k != 'predictions_sha256'}
    (PUBLIC / 'VERIFICATION_SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
    (PUBLIC / 'RESULTS_REPORT.md').write_text(format_report(aggregate, verification))
    (PUBLIC / 'COMPLETION_CHECK.json').write_text(json.dumps({'status': 'complete', 'analysis_verified': True,
                                                            'paper_edited': False, 'online_edited': False,
                                                            'local_analysis_cost_usd': 0}, indent=2) + '\n')
    print(json.dumps({'status': 'aggregate_report_published', 'directory': str(PUBLIC)}))


if __name__ == '__main__':
    main()
