"""Post-primary within-runtime ranking diagnostic; no models are refitted."""
import json
import numpy as np
from .recover import ROOT, WORK, SOURCE, plain_load, digest
from .verify import pairwise_auc


def make_cells(y, folds, runtimes):
    cells = []
    for runtime in sorted(set(runtimes)):
        for fold in sorted(set(folds)):
            indices = np.flatnonzero((runtimes == runtime) & (folds == fold))
            if set(y[indices]) != {0, 1}:
                raise ValueError('Each runtime/fold cell must contain both classes')
            cells.append((runtime, int(fold), indices))
    return cells


def cell_means(y, scores, cells):
    return {key: float(np.mean([pairwise_auc(y[ix], values[ix]) for _, _, ix in cells]))
            for key, values in scores.items()}


def main():
    rows = json.loads((WORK / 'private/temporal_rows.json').read_text())
    oof_path = WORK / 'private/fair_temporal_oof.npz'
    oof = np.load(oof_path, allow_pickle=False)
    y, folds = oof['y'], oof['fold_ids']
    assert np.array_equal(y, [r['label'] for r in rows])
    runtimes = []
    for row in rows:
        record = plain_load(SOURCE / 'data/baseline/runs' / (row['run_id'] + '.pkl'))
        metadata = record['metadata']
        runtimes.append(str(metadata['torch_version']) + ' / ' + str(metadata['transformers_version']))
    runtimes = np.array(runtimes)
    assert len(set(runtimes)) == 3
    cells = make_cells(y, folds, runtimes)
    assert len(cells) == 15
    scores = {'initial': oof['initial'], 'terminal': oof['terminal']}
    observed = cell_means(y, scores, cells)
    rng = np.random.default_rng(20260824 + 80000)
    draws = np.empty(2000)
    class_cells = [(ix[y[ix] == 0], ix[y[ix] == 1]) for _, _, ix in cells]
    for draw in range(len(draws)):
        sampled = []
        for negative, positive in class_cells:
            ix = np.concatenate([rng.choice(negative, len(negative), replace=True),
                                 rng.choice(positive, len(positive), replace=True)])
            sampled.append(('', 0, ix))
        values = cell_means(y, scores, sampled)
        draws[draw] = values['terminal'] - values['initial']
    counts = [{'runtime': runtime, 'fold': fold, 'TC': int(y[ix].sum()), 'FC': int(len(ix)-y[ix].sum())}
              for runtime, fold, ix in cells]
    by_runtime = {runtime: cell_means(y, scores, [cell for cell in cells if cell[0] == runtime])
                  for runtime in sorted(set(runtimes))}
    report = {'status': 'complete', 'analysis_timing': 'Post-primary, motivated by recovered mixed-runtime provenance.',
              'estimand': 'Equal mean of within-runtime, within-outer-fold AUROC across all 15 cells; frozen primary OOF predictions, no refitting.',
              'mean_within_runtime_fold_auroc': observed, 'by_runtime': by_runtime, 'cells': counts,
              'paired_difference': {'estimate': observed['terminal']-observed['initial'],
                                    'ci_low': float(np.quantile(draws, .025)), 'ci_high': float(np.quantile(draws, .975)),
                                    'n_boot': len(draws), 'seed': 20260824+80000},
              'scope': 'Conditional on fitted models and runtime/fold/class counts. Does not test held-out-runtime transfer or identify effects caused by software.',
              'oof_sha256': digest(oof_path)}
    out = ROOT / 'experiments/iclr_2027_cpu_revision/runtime_stratified_diagnostic.json'
    out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'status': 'complete', 'cells': len(cells)}))


if __name__ == '__main__':
    main()
