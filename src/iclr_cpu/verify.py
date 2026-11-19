"""Independent aggregate checks against the retained private predictions."""
import json
import numpy as np
from .recover import ROOT, WORK, digest

OUT = ROOT / 'experiments/iclr_2027_cpu_revision'


def pairwise_auc(y, scores):
    y, scores = np.asarray(y), np.asarray(scores)
    if y.shape != scores.shape or y.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError('Invalid held-out predictions')
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('AUROC needs both binary classes')
    positive = scores[y == 1][:, None]
    negative = scores[y == 0][None, :]
    return float(np.mean((positive > negative) + .5 * (positive == negative)))


def close(actual, expected):
    if not np.isfinite(actual) or not np.isfinite(expected) or abs(actual - expected) > 1e-12:
        raise AssertionError('Saved predictions and reported aggregate disagree')


def main():
    pairs = [
        ('fair_temporal.json', 'fair_temporal_oof.npz', 'terminal', 'initial'),
        ('auc_selected_temporal_sensitivity.json', 'auc_selected_temporal_oof.npz', 'terminal', 'initial'),
        ('strict_stacking.json', 'strict_stacking_oof.npz', 'metadata_plus_initial_plus_terminal', 'metadata_plus_initial'),
        ('lexical_baselines.json', 'lexical_oof.npz', 'terminal_hidden', 'combined'),
    ]
    reference = np.load(WORK / 'private/fair_temporal_oof.npz', allow_pickle=False)
    y, folds = reference['y'], reference['fold_ids']
    assert len(y) == 1436 and int(y.sum()) == 190 and set(folds) == set(range(5))
    checks = []
    for report_name, prediction_name, left, right in pairs:
        report_path = OUT / report_name
        prediction_path = WORK / 'private' / prediction_name
        report = json.loads(report_path.read_text())
        assert report['status'] == 'complete'
        saved = np.load(prediction_path, allow_pickle=False)
        assert np.array_equal(saved['y'], y) and np.array_equal(saved['fold_ids'], folds)
        means = {}
        for key, expected in report['results']['macro_mean_fold_auroc'].items():
            aucs = [pairwise_auc(y[folds == f], saved[key][folds == f]) for f in range(5)]
            means[key] = float(np.mean(aucs))
            close(means[key], expected)
            for actual, expected_fold in zip(aucs, report['results']['fold_aurocs'][key], strict=True):
                close(actual, expected_fold)
        delta = report['results']['paired_difference']
        close(means[left] - means[right], delta['estimate_macro_mean_fold_delta_auroc'])
        checks.append({'report': report_name, 'report_sha256': digest(report_path),
                       'predictions_sha256': digest(prediction_path), 'check': 'All fold and mean AUROCs agree with independent pairwise ranking.'})
    receipt = {'status': 'passed', 'checks': checks,
               'scope': 'Independent arithmetic and prediction/cohort consistency. Not independent data collection, human verification, or full retraining.'}
    (OUT / 'FINAL_VERIFICATION.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'status': 'passed', 'reports_checked': len(checks)}))


if __name__ == '__main__':
    main()
