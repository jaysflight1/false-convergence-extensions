"""Fixed-budget evaluation of saved OOF scores; no fitting or external access."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np

ROOT = Path('restricted_inputs')
PUBLIC = Path('operating_points_output')
PRIVATE = PUBLIC / 'private'
ORIGINAL = ROOT / 'verifier'
SYSTEMS = ('terminal', 'verifier', 'verifier_only_stack', 'verifier_terminal_stack')
BUDGETS = (.10, .25, .50)
CONTRASTS = (
    ('combined_minus_matched_verifier', 'verifier_terminal_stack', 'verifier_only_stack'),
    ('combined_minus_terminal', 'verifier_terminal_stack', 'terminal'),
    ('terminal_minus_raw_verifier', 'terminal', 'verifier'),
    ('matched_minus_raw_verifier', 'verifier_only_stack', 'verifier'),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ap(y, scores):
    """Noninterpolated AP, treating ties as a single threshold."""
    y, scores = np.asarray(y), np.asarray(scores)
    require(y.shape == scores.shape and y.ndim == 1 and np.isfinite(scores).all(),
            'Invalid AP inputs')
    require(np.isin(y, (0, 1)).all() and 0 < y.sum() < len(y), 'AP requires two classes')
    order = np.argsort(-scores, kind='stable')
    yy, ss = y[order], scores[order]
    ends = np.r_[np.flatnonzero(ss[:-1] != ss[1:]), len(ss) - 1]
    tp = np.cumsum(yy)[ends]
    recall_increments = np.diff(np.r_[0, tp]) / float(yy.sum())
    return float(np.sum(recall_increments * tp / (ends + 1)))


def auc(y, scores):
    """Pairwise rank AUROC with half credit for tied pairs."""
    order = np.argsort(scores, kind='stable')
    yy, ss = np.asarray(y)[order], np.asarray(scores)[order]
    starts = np.r_[0, np.flatnonzero(ss[:-1] != ss[1:]) + 1]
    ends = np.r_[starts[1:], len(ss)]
    pos = np.add.reduceat(yy.astype(float), starts)
    neg = ends - starts - pos
    lower_neg = np.cumsum(neg) - neg
    return float(np.sum(pos * (lower_neg + .5 * neg)) / (yy.sum() * (len(yy) - yy.sum())))


def metrics(y, scores, folds, tie_keys):
    """Fold-mean discrimination; aggregate counts after within-fold ranking."""
    n, tc = len(y), int(np.sum(y))
    fc = n - tc
    require(0 < tc < n, 'Two classes required')
    result = {'mean_fold_auroc': 0., 'mean_fold_ap_TC': 0., 'mean_fold_ap_FC': 0.}
    counts = {(direction, b): [0, 0] for direction in ('retain', 'flag') for b in BUDGETS}
    unique_folds = np.unique(folds)
    for fold in unique_folds:
        ix = np.flatnonzero(folds == fold)
        yy, ss, tt = y[ix], scores[ix], tie_keys[ix]
        result['mean_fold_auroc'] += auc(yy, ss) / len(unique_folds)
        result['mean_fold_ap_TC'] += ap(yy, ss) / len(unique_folds)
        result['mean_fold_ap_FC'] += ap(1 - yy, -ss) / len(unique_folds)
        for direction, orient in (('retain', -1), ('flag', 1)):
            order = np.lexsort((tt, orient * ss))
            for b in BUDGETS:
                k = math.ceil(b * len(ix))
                selected_tc = int(yy[order[:k]].sum())
                counts[(direction, b)][0] += k
                counts[(direction, b)][1] += selected_tc
    for (direction, b), (selected, selected_tc) in counts.items():
        pre = f'{direction}_{int(100*b)}pct/'
        selected_fc = selected - selected_tc
        vals = {'selected_n': selected, 'selected_TC': selected_tc, 'selected_FC': selected_fc,
                'actual_budget': selected / n, 'remaining_TC': tc - selected_tc,
                'remaining_FC': fc - selected_fc}
        if direction == 'retain':
            vals.update(correctness=selected_tc / selected, error_fraction=selected_fc / selected,
                        TC_recall=selected_tc / tc)
        else:
            vals.update(FC_precision=selected_fc / selected, FC_recall=selected_fc / fc,
                        false_flag_fraction=selected_tc / tc,
                        unflagged_correctness=(tc - selected_tc) / (n - selected))
        result.update({pre + k: float(v) for k, v in vals.items()})
    return result


def load_inputs(protocol):
    p = ORIGINAL / 'analysis/private/oof_predictions.npz'
    require(digest(p) == protocol['source_oof_sha256'], 'OOF hash differs from frozen protocol')
    receipt = json.loads((ORIGINAL / 'analysis/private/independent_verification.json').read_text())
    require(receipt['status'] == 'passed' and receipt['predictions_sha256'] == digest(p),
            'Independent verification receipt does not bind these predictions')
    agg_path = ORIGINAL / 'analysis/aggregate_results.json'
    require(digest(agg_path) == receipt['aggregate_sha256'], 'Original aggregate receipt changed')
    agg = json.loads(agg_path.read_text())
    identity = json.loads((ORIGINAL / 'analysis/run_identity.json').read_text())['identity']
    rows_path = ROOT / 'temporal_rows.json'
    mapping_path = ROOT / 'mapping.json'
    require(digest(rows_path) == identity['inputs']['cohort'] and
            digest(mapping_path) == identity['inputs']['mapping'], 'Historical row binding changed')
    rows = json.loads(rows_path.read_text())
    mapping = json.loads(mapping_path.read_text())['rows']
    with np.load(p, allow_pickle=False) as d:
        y, folds, ids = d['y'].copy(), d['fold_ids'].copy(), d['transport_ids'].copy()
        predictions = {name: d[name].copy() for name in SYSTEMS}
    require(len(y) == len(rows) == len(set(r['question_id'] for r in rows)) ==
            len(set(ids.tolist())) == 1436 and int(y.sum()) == 190, 'Cohort identity/count mismatch')
    require(np.array_equal(y, [r['label'] for r in rows]) and
            ids.tolist() == [r['transport_id'] for r in mapping] and
            [r['run_id'] for r in rows] == [r['run_id'] for r in mapping], 'Row alignment changed')
    with np.load(ORIGINAL / 'collection/verifier_scores.npz', allow_pickle=False) as d:
        require(np.array_equal(d['transport_ids'], ids) and
                np.array_equal(d['probabilities'], predictions['verifier']), 'Raw verifier mismatch')
    splits = json.loads((ORIGINAL / 'analysis/private/splits.json').read_text())
    exposure = np.zeros(len(y), dtype=int)
    for f, split in enumerate(splits):
        tr, te = np.asarray(split['train_idx']), np.asarray(split['test_idx'])
        require(len(set(tr.tolist()) & set(te.tolist())) == 0 and len(tr) + len(te) == len(y),
                'Train/test overlap or missing partition')
        exposure[te] += 1
        require(np.all(folds[te] == f), 'Fold identity mismatch')
        fold_path = ORIGINAL / f'analysis/private/fold_{f}.npz'
        saved_receipt = json.loads((ORIGINAL / f'analysis/private/fold_{f}.json').read_text())
        require(digest(fold_path) == saved_receipt['npz_sha256'], 'Original fold receipt changed')
        with np.load(fold_path, allow_pickle=False) as d:
            require(np.array_equal(d['train_idx'], tr) and np.array_equal(d['test_idx'], te),
                    'Saved train/test partition mismatch')
            for name in SYSTEMS:
                require(np.array_equal(d[name], predictions[name][te]), 'Per-fold prediction mismatch')
    require(np.all(exposure == 1) and len(splits) == 5, 'OOF membership is not exactly once')
    for name, s in predictions.items():
        require(s.shape == y.shape and np.isfinite(s).all(), f'Invalid saved scores: {name}')
    tie_keys = np.asarray([int(hashlib.sha256(v.encode()).hexdigest()[:16], 16) for v in ids], dtype=np.uint64)
    require(len(np.unique(tie_keys)) == len(y), 'Tie-key digest collision')
    return y, folds, predictions, tie_keys, agg['results'], {'source_oof_sha256': digest(p),
            'original_verification_sha256': digest(ORIGINAL / 'analysis/private/independent_verification.json'),
            'original_aggregate_sha256': digest(agg_path), 'original_rows_sha256': digest(rows_path),
            'original_mapping_sha256': digest(mapping_path)}


def summarize(estimate, draws):
    return {'estimate': float(estimate), 'ci_low': float(np.quantile(draws, .025)),
            'ci_high': float(np.quantile(draws, .975))}


def main():
    started = time.monotonic()
    protocol_path = PUBLIC / 'FROZEN_PROTOCOL.json'
    protocol = json.loads(protocol_path.read_text())
    require(not (PUBLIC / 'aggregate_results.json').exists(), 'Refusing to overwrite a completed run')
    y, folds, predictions, ties, previous, bindings = load_inputs(protocol)
    point = {name: metrics(y, score, folds, ties) for name, score in predictions.items()}
    max_auc_error = max(abs(point[name]['mean_fold_auroc'] - previous['macro_mean_fold_auroc'][name])
                        for name in SYSTEMS)
    require(max_auc_error < 1e-12, 'Original AUROCs not reproduced')
    keys = sorted(point[SYSTEMS[0]])
    draws = protocol['uncertainty']['draws']
    sample = np.empty((draws, len(SYSTEMS), len(keys)), dtype=float)
    ix_folds = [np.flatnonzero(folds == f) for f in range(5)]
    rng = np.random.default_rng(protocol['uncertainty']['seed'])
    invalid = 0
    for r in range(draws):
        while True:
            pieces = [rng.choice(ix, len(ix), replace=True) for ix in ix_folds]
            if all(0 < y[ix].sum() < len(ix) for ix in pieces):
                break
            invalid += 1
        ix = np.concatenate(pieces)
        for j, name in enumerate(SYSTEMS):
            m = metrics(y[ix], predictions[name][ix], folds[ix], ties[ix])
            sample[r, j] = [m[k] for k in keys]
        if (r + 1) % 200 == 0:
            require(time.monotonic() - started < protocol['resources']['max_wall_seconds'], 'Wall limit exceeded')
            require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30 < 1, 'Memory cap exceeded')
            print(json.dumps({'bootstrap_done': r + 1, 'elapsed_seconds': round(time.monotonic()-started, 2)}), flush=True)
    summaries = {name: {k: summarize(point[name][k], sample[:, j, a]) for a, k in enumerate(keys)}
                 for j, name in enumerate(SYSTEMS)}
    contrasts = {name: {k: summarize(point[left][k] - point[right][k],
                        sample[:, SYSTEMS.index(left), a] - sample[:, SYSTEMS.index(right), a])
                        for a, k in enumerate(keys)} for name, left, right in CONTRASTS}
    rank_equal = all(np.array_equal(np.lexsort((ties[ix], predictions['verifier'][ix])),
                                  np.lexsort((ties[ix], predictions['verifier_only_stack'][ix])))
                     for ix in ix_folds)
    per_fold = [{ 'n': len(ix), 'TC': int(y[ix].sum()), 'FC': int((1-y[ix]).sum()),
                'TC_prevalence': float(y[ix].mean()),
                'scores': {name: {'AUROC': auc(y[ix], s[ix]), 'AP_TC': ap(y[ix], s[ix]),
                                 'AP_FC': ap(1-y[ix], -s[ix])} for name, s in predictions.items()}}
                for ix in ix_folds]
    result = {'status': 'complete', 'protocol': protocol, 'protocol_sha256': digest(protocol_path),
              'source_sha256': digest(__file__), 'bindings': bindings,
              'n': len(y), 'TC': int(y.sum()), 'FC': int((1-y).sum()),
              'TC_prevalence': float(y.mean()), 'FC_prevalence': float(1-y.mean()),
              'folds': per_fold, 'metrics': summaries, 'contrasts': contrasts,
              'bootstrap_valid': draws, 'bootstrap_rejected_single_class': invalid,
              'original_mean_fold_AUROC_max_error': max_auc_error,
              'raw_and_matched_verifier_within_fold_orders_equal': rank_equal,
              'resources': {'elapsed_seconds': time.monotonic()-started,
                            'peak_RSS_MiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                            'numpy_version': np.__version__, 'pid': os.getpid()}}
    PRIVATE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRIVATE / 'operating_points_bootstrap.npz', values=sample,
                        systems=np.asarray(SYSTEMS), metrics=np.asarray(keys))
    (PUBLIC / 'aggregate_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': 'complete', 'resources': result['resources'],
                      'AUROC_reproduction_error': max_auc_error,
                      'verifier_orders_equal': rank_equal}), flush=True)


if __name__ == '__main__':
    import argparse, shutil
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    ROOT, PUBLIC = args.inputs.resolve(), args.output.resolve()
    ORIGINAL, PRIVATE = ROOT / 'verifier', PUBLIC / 'private'
    PUBLIC.mkdir(parents=True, exist_ok=True)
    protocol = Path(__file__).resolve().parents[1] / 'FROZEN_PROTOCOL.json'
    if not (PUBLIC / protocol.name).exists(): shutil.copy2(protocol, PUBLIC / protocol.name)
    main()
