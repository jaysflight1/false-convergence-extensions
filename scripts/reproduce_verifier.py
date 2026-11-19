"""Rerun the released verifier fitting method on an authorized private archive.

This offline release entrypoint creates a new run. It does not bypass or rewrite
historical freeze receipts. No benchmark text is parsed or sent to a service.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from src.iclr_reasoning_analysis import evaluation as ev
from src.iclr_semantic import evaluation as base
from src.iclr_semantic.verify_results import COHORT_SHA256, SPLIT_SHA256
from src.iclr_cpu.splits import nested_splits


def load_archive(spec):
    private = Path(spec['cpu_private'])
    rows = json.loads((private / 'temporal_rows.json').read_text())
    y = np.asarray([r['label'] for r in rows], dtype=np.int8)
    groups = np.asarray([r['question_id'] for r in rows])
    cohort = base.json_hash([[r['run_id'], r['question_id'], r['label'], r['final_round']] for r in rows])
    if len(rows) != 1436 or int(y.sum()) != 190 or len(set(groups)) != 1436 or cohort != COHORT_SHA256:
        raise ValueError('Wrong audited cohort')
    splits = nested_splits(y, groups)
    base.validate_splits(y, groups, splits)
    if base.json_hash(splits) != SPLIT_SHA256:
        raise ValueError('Original question folds changed')
    expected = json.loads(Path(spec['cpu_run_manifest']).read_text())['packages']
    runtime = base.runtime_identity()
    if any(expected[k] != runtime[k] for k in ('numpy', 'scipy', 'scikit-learn')):
        raise ValueError('Numerical runtime differs from selection archive')
    outer, inner, caches = base.load_historical_selections(rows, y, groups, splits, private)
    arrays = base.TerminalArrays(rows, spec['terminal_arrays'], json.loads((private / 'activation_receipts.json').read_text()))
    array_identity = arrays.validate()
    probabilities, ids, manifest = ev.validate_collection(spec['collection'], spec['mapping'], spec['approved_inputs'], rows)
    folds = np.full(len(y), -1, dtype=np.int8)
    for f, split in enumerate(splits):
        folds[split['test_idx']] = f
    with np.load(private / 'fair_temporal_oof.npz', allow_pickle=False) as data:
        if not np.array_equal(data['y'], y) or not np.array_equal(data['fold_ids'], folds):
            raise ValueError('Historical comparator order mismatch')
        terminal = np.array(data['terminal'])
    identity = {'cohort_sha256': cohort, 'split_sha256': base.json_hash(splits), 'runtime': runtime,
                'activation_identity_sha256': array_identity, 'selection_cache_sha256': caches,
                'collection_manifest_sha256': base.file_hash(Path(spec['collection']) / 'manifest.json'),
                'entrypoint_sha256': base.file_hash(__file__), 'analysis_sha256': base.file_hash(ev.__file__),
                'helper_sha256': base.file_hash(base.__file__)}
    return y, probabilities, ids, splits, folds, arrays, outer, inner, terminal, manifest, identity


def evaluate(y, probabilities, splits, folds, layer, outer, inner, expected_terminal, draws=2000):
    predictions = {name: np.full(len(y), np.nan) for name in ev.NAMES}
    decisions = []
    for f, split in enumerate(splits):
        values, decision, _ = ev.fit_outer_fold(probabilities, y, split, layer, outer[f], inner[f], f)
        for name, scores in values.items():
            predictions[name][split['test_idx']] = scores
        decisions.append(decision)
    error = float(np.max(np.abs(np.asarray(base.fold_aurocs(y, predictions['terminal'], folds)) - base.fold_aurocs(y, expected_terminal, folds))))
    if error > 1e-12:
        raise ValueError('Original terminal AUROC failed reproduction')
    return predictions, decisions, ev.metrics(y, predictions, folds, draws=draws), error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Output must be a new directory; historical artifacts are never overwritten')
    spec = json.loads(args.input_manifest.read_text())
    values = load_archive(spec)
    y, p, ids, splits, folds, arrays, outer, inner, terminal, manifest, identity = values
    with threadpool_limits(limits=2):
        predictions, choices, results, error = evaluate(y, p, splits, folds, arrays.layer, outer, inner, terminal)
    base.atomic_npz(args.output / 'private/oof_predictions.npz', **predictions, y=y, fold_ids=folds, transport_ids=ids)
    base.atomic_json(args.output / 'aggregate_results.json', {
        'status': 'complete', 'n': len(y), 'n_tc': int(y.sum()), 'n_fc': int(len(y)-y.sum()),
        'identity': identity, 'results': results, 'selection_decisions': choices,
        'terminal_reproduction_max_fold_auroc_error': error,
        'collector_summary': ev.safe_collector_summary(manifest),
        'scope': 'New offline reproduction with released code; not the original frozen run. Conditional bootstrap; no collection or training/selection uncertainty.'})
    print(json.dumps({'status': 'complete', 'n': len(y), 'new_offline_reproduction': True}))


if __name__ == '__main__':
    main()
