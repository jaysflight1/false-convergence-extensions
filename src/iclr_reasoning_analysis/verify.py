"""Independent rank-sum/bootstrap calculations and direct terminal/meta refits.

Does not import the new evaluator. No text reads or network calls.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src.iclr_semantic.verify_results import (file_hash, json_hash, rank_auc, require,
                                            reconstruct_splits, COHORT_SHA256, SPLIT_SHA256)

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'local_analysis/iclr_2027_reasoning_20260924'
NAMES = ('verifier', 'terminal', 'verifier_only_stack', 'verifier_terminal_stack')
CONTRASTS = (
    ('primary_terminal_increment', 'verifier_terminal_stack', 'verifier_only_stack'),
    ('terminal_minus_raw_verifier', 'terminal', 'verifier'),
    ('stack_minus_terminal', 'verifier_terminal_stack', 'terminal'),
    ('calibrated_minus_raw_verifier', 'verifier_only_stack', 'verifier'),
    ('stack_minus_raw_verifier', 'verifier_terminal_stack', 'verifier'))


def compare_tree(saved, expected, tolerance=1e-12):
    if isinstance(expected, dict):
        require(isinstance(saved, dict) and set(expected) <= set(saved), 'Missing numeric verification fields')
        return max((compare_tree(saved[k], v, tolerance) for k, v in expected.items()), default=0.)
    left, right = np.asarray(saved), np.asarray(expected)
    require(left.shape == right.shape and np.isfinite(left).all(), 'Numeric shape or value mismatch')
    error = float(np.max(np.abs(left - right)))
    require(error <= tolerance, 'Independent numerical verification failed')
    return error


def recompute(y, predictions, folds, draws=2000, seed=20370924):
    require(set(predictions) == set(NAMES), 'Unexpected prediction systems')
    indices = [np.flatnonzero(folds == fold) for fold in range(5)]
    fold_auc = {name: [rank_auc(y[ix], p[ix]) for ix in indices] for name, p in predictions.items()}
    means = {name: float(np.mean(values)) for name, values in fold_auc.items()}
    samples, invalid = {name: [] for name in predictions}, 0
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        drawn = [rng.choice(ix, size=len(ix), replace=True) for ix in indices]
        if any(np.unique(y[ix]).size != 2 for ix in drawn):
            invalid += 1
            continue
        for name, scores in predictions.items():
            samples[name].append(float(np.mean([rank_auc(y[ix], scores[ix]) for ix in drawn])))
    require(samples[NAMES[0]], 'No valid bootstrap draws')
    contrasts = {}
    for name, left, right in CONTRASTS:
        values = np.asarray(samples[left]) - samples[right]
        contrasts[name] = {'estimate': means[left] - means[right],
                           'fold_differences': (np.asarray(fold_auc[left]) - fold_auc[right]).tolist(),
                           'ci_low': float(np.quantile(values, .025)),
                           'ci_high': float(np.quantile(values, .975))}
    return {'macro_mean_fold_auroc': means, 'fold_aurocs': fold_auc, 'contrasts': contrasts,
            'bootstrap_valid': len(samples[NAMES[0]]), 'bootstrap_invalid': invalid}


def direct_fit(xtrain, ytrain, xtest, c, seed, normalize=False):
    model = LogisticRegression(C=c, class_weight='balanced', solver='lbfgs',
                               max_iter=2000, tol=.0001, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(xtrain, ytrain)
    score = model.decision_function(xtest)
    if normalize:
        train_score = model.decision_function(xtrain)
        scale = float(np.std(train_score)) or 1.
        score = (score - float(np.mean(train_score))) / scale
    return score


def direct_refits(p, y, splits, choices, terminal_layer):
    bounded_p = np.minimum(np.maximum(p, 1e-6), 1 - 1e-6)
    raw = np.log(bounded_p / (1 - bounded_p))
    predictions = {name: np.full(len(y), np.nan) for name in NAMES}
    evidence = []
    def norm(fit, valid):
        scale = float(raw[fit].std()) or 1.
        return (raw[valid] - raw[fit].mean()) / scale
    for f, split in enumerate(splits):
        tr, te = np.asarray(split['train_idx']), np.asarray(split['test_idx'])
        inner_v, inner_t = np.full(len(y), np.nan), np.full(len(y), np.nan)
        decision = choices[f]
        for i, (fit, valid) in enumerate(split['inner_splits']):
            fit, valid = np.asarray(fit), np.asarray(valid)
            x = terminal_layer(decision['terminal_inner_layers'][i])
            inner_t[valid] = direct_fit(x[fit], y[fit], x[valid], .01, 20260824 + i, True)
            inner_v[valid] = norm(fit, valid)
        x = terminal_layer(decision['terminal_outer_layer'])
        test_t = direct_fit(x[tr], y[tr], x[te], .01, 20260824 + f, True)
        test_v = norm(tr, te)
        predictions['verifier'][te] = p[te]
        predictions['terminal'][te] = direct_fit(x[tr], y[tr], x[te], .01, 20260824 + f)
        for name, a, b in (
            ('verifier_only_stack', inner_v[tr, None], test_v[:, None]),
            ('verifier_terminal_stack', np.column_stack([inner_v[tr], inner_t[tr]]),
             np.column_stack([test_v, test_t]))):
            predictions[name][te] = direct_fit(a, y[tr], b, 1., 20260824 + f)
        evidence.append({'crossfit_verifier': inner_v[tr], 'crossfit_terminal': inner_t[tr],
                         'test_normalized_verifier': test_v, 'test_normalized_terminal': test_t})
    return predictions, evidence


def cache_winners(path):
    cache = json.loads(Path(path).read_text())
    require(set(cache['layers']) == {str(i) for i in range(60)}, 'Selection cache missing a layer')
    count = len(cache['layers']['0'])
    out = []
    for f in range(count):
        table = []
        for layer in range(60):
            row = cache['layers'][str(layer)][f]
            require(row['layer'] == layer, 'Layer identity changed')
            for field, mean in [('inner_balanced_accuracy', 'mean_balanced_accuracy'), ('inner_auroc', 'mean_auroc')]:
                require(len(row[field]) == 4 and np.isfinite(row[field]).all(), 'Invalid selection metrics')
                require(abs(np.mean(row[field]) - row[mean]) <= 1e-12, 'Selection mean mismatch')
            table.append(row)
        out.append(sorted(table, key=lambda r: (-r['mean_balanced_accuracy'], -r['mean_auroc'], r['layer']))[0]['layer'])
    return out


def verify_completion_amendment(collection, manifest, parent_identity, bound_identity,
                                amendment_path=None, resume_source=None):
    collection = Path(collection)
    amendment_path = amendment_path or ROOT / 'experiments/iclr_2027_reasoning_verifier/COMPLETION_AMENDMENT_V2.json'
    resume_source = resume_source or ROOT / 'src/iclr_reasoning_collector/resume_v2.py'
    amended = json.loads(Path(amendment_path).read_text())
    receipt_path = collection / 'completion_amendment_identity.json'
    receipt = json.loads(receipt_path.read_text())
    wrapper = receipt['identity']
    saved = manifest.get('completion_amendment', {})
    expected = {'amendment_sha256': file_hash(amendment_path), 'source_sha256': file_hash(resume_source),
                'parent_identity_sha256': json_hash(parent_identity)}
    require(all(saved.get(k) == wrapper.get(k) == v for k, v in expected.items()), 'Completion amendment binding differs')
    require(receipt['identity_sha256'] == json_hash(wrapper) == saved.get('identity_sha256')
            and saved.get('identity_file_sha256') == file_hash(receipt_path)
            and wrapper.get('parent_identity_file_sha256') == file_hash(collection / 'identity.json'),
            'Completion amendment identity differs')
    require(amended['parent_identity_sha256'] == expected['parent_identity_sha256'], 'Amendment parent differs')
    for field, value in {'additional_max_output_tokens': 32768, 'research_cases_complete_at_amendment': 890,
                         'scientific_analysis_protocol_changed': False}.items():
        require(amended.get(field) == saved.get(field) == value, 'Amendment scope/disclosure differs')
    require(amended['completion_attempts_per_case'] == 3 and amended['total_usage_cap_usd'] == 95, 'Completion amendment limits differ')
    for public_key, parent_key in [('original_protocol_sha256', 'protocol_sha256'),
                                   ('original_prompt_sha256', 'prompt_sha256'),
                                   ('original_collector_source_sha256', 'source_sha256')]:
        require(amended[public_key] == parent_identity[parent_key], 'Original collector binding changed')
    count = saved['amended_case_count']
    require(type(count) is int and 1 <= count <= 546, 'Invalid amended final case count')
    require(saved['preserved_pre_amendment_items'] == 892 and saved['pre_amendment_item_hashes_preserved'] is True,
            'Pre-amendment item preservation absent')
    verified = {**expected, 'identity_sha256': receipt['identity_sha256'],
                'identity_file_sha256': file_hash(receipt_path), 'additional_max_output_tokens': 32768,
                'research_cases_complete_at_amendment': 890, 'scientific_analysis_protocol_changed': False,
                'amended_case_count': count}
    require(verified == bound_identity, 'Analysis amendment identity differs from independently verified receipt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, default=WORK / 'analysis')
    parser.add_argument('--collection', type=Path, default=WORK / 'collection')
    parser.add_argument('--output', type=Path, default=WORK / 'analysis/private/independent_verification.json')
    args = parser.parse_args()
    require(not args.output.exists(), 'Independent receipt already exists')
    evaluation, collection = args.evaluation, args.collection
    run = json.loads((evaluation / 'run_identity.json').read_text())
    aggregate = json.loads((evaluation / 'aggregate_results.json').read_text())
    identity = run['identity']
    require(aggregate['status'] == 'complete' and run['identity_sha256'] == aggregate['identity_sha256'] == json_hash(identity), 'Run identity mismatch')
    freeze = WORK / 'analysis_pre_comparison_freeze_v2.json'
    require(identity['pre_run_freeze_sha256'] == file_hash(freeze), 'Pre-outcome freeze changed')
    freeze_record = json.loads(freeze.read_text())
    require(freeze_record['status'] == 'frozen_before_scientific_comparison'
            and freeze_record['original_analysis_freeze_sha256'] == file_hash(WORK / 'analysis_pre_run_freeze.json'),
            'Original analysis freeze or technical amendment boundary changed')
    for path, digest in freeze_record['files'].items():
        require(file_hash(ROOT / path) == digest, 'Frozen file changed')
    for path, digest in identity['sources'].items():
        require(file_hash(ROOT / path) == digest, 'Analysis source changed')
    protocol = ROOT / 'experiments/iclr_2027_reasoning_verifier_analysis/FROZEN_PROTOCOL.json'
    require(identity['protocol_sha256'] == file_hash(protocol) and json.loads(protocol.read_text()) == aggregate['protocol'], 'Protocol changed')
    historical = ROOT / 'local_analysis/iclr_2027_cpu_20260915/private'
    semantic = ROOT / 'local_analysis/iclr_2027_semantic_20260923'
    input_paths = {'cohort': historical / 'temporal_rows.json', 'mapping': semantic / 'export/private/mapping.json',
                   'activation_receipts': historical / 'activation_receipts.json',
                   'historical_manifest': historical.parent / 'run_manifest.json',
                   'historical_temporal_predictions': historical / 'fair_temporal_oof.npz'}
    original_verification = semantic / 'private/independent_verification.json'
    require(file_hash(original_verification) == identity['original_verification_sha256'], 'Original verification changed')
    verified = json.loads(original_verification.read_text())
    require(verified['status'] == 'passed', 'Original input verification failed')
    for name, path in input_paths.items():
        require(file_hash(path) == identity['inputs'][name] == verified['verified_file_sha256'][name], 'Original input hash changed')
    rows = json.loads(input_paths['cohort'].read_text())
    mapping = json.loads(input_paths['mapping'].read_text())
    y = np.asarray([r['label'] for r in rows], dtype=np.int8)
    groups = [r['question_id'] for r in rows]
    ids = [r['transport_id'] for r in mapping['rows']]
    require(len(rows) == len(set(groups)) == len(set(ids)) == 1436 and int(y.sum()) == 190, 'Cohort counts changed')
    require([r['run_id'] for r in rows] == [r['run_id'] for r in mapping['rows']], 'Mapping order changed')
    cohort_hash = json_hash([[r['run_id'], r['question_id'], r['label'], r['final_round']] for r in rows])
    require(cohort_hash == identity['cohort_sha256'] == COHORT_SHA256, 'Cohort hash differs')
    splits = reconstruct_splits(groups)
    require(json_hash(splits) == identity['split_sha256'] == SPLIT_SHA256, 'Independent folds differ')
    require(splits == json.loads((evaluation / 'private/splits.json').read_text()), 'Saved splits differ')
    folds = np.full(len(rows), -1, dtype=np.int8)
    for f, split in enumerate(splits):
        folds[split['test_idx']] = f
    manifest = json.loads((collection / 'manifest.json').read_text())
    require(file_hash(collection / 'manifest.json') == identity['collection_manifest_sha256'], 'Collection manifest changed')
    require(file_hash(collection / 'identity.json') == identity['collection_identity_sha256'], 'Collector identity changed')
    collector_receipt = json.loads((collection / 'identity.json').read_text())
    collector_identity = collector_receipt['identity']
    require(collector_receipt['identity_sha256'] == manifest['identity_sha256'] == json_hash(collector_identity)
            and collector_identity['model_config'] == manifest['model_config'], 'Collector identity or configuration mismatch')
    for key, path in {
        'protocol_sha256': ROOT / 'experiments/iclr_2027_reasoning_verifier/FROZEN_PROTOCOL.json',
        'prompt_sha256': ROOT / 'experiments/iclr_2027_reasoning_verifier/PROMPT.txt',
        'source_sha256': ROOT / 'src/iclr_reasoning_collector/collect.py'}.items():
        require(collector_identity[key] == file_hash(path), 'Collector protocol, prompt or source changed')
    verify_completion_amendment(collection, manifest, collector_identity, identity['completion_amendment'])
    require(manifest['status'] == 'complete' and manifest['n'] == len(rows) and manifest['incomplete_count'] == 0, 'Incomplete collection')
    require(file_hash(collection / 'verifier_scores.npz') == identity['collection_scores_sha256'] == manifest['scores_sha256'], 'Collection scores changed')
    require(manifest['mapping_sha256'] == file_hash(input_paths['mapping']) and manifest['input_sha256'] == file_hash(semantic / 'export/remote/inputs.jsonl'), 'Approved input binding changed')
    with np.load(collection / 'verifier_scores.npz', allow_pickle=False) as data:
        require(set(data.files) == {'transport_ids', 'probabilities'} and data['transport_ids'].tolist() == ids, 'Collected score order differs')
        p = np.asarray(data['probabilities'], dtype=float)
    require(p.shape == y.shape and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)), 'Invalid verifier probabilities')
    with np.load(evaluation / 'private/oof_predictions.npz', allow_pickle=False) as data:
        require(set(data.files) == set(NAMES) | {'y', 'fold_ids', 'transport_ids'}, 'Prediction system fields differ')
        require(np.array_equal(data['y'], y) and np.array_equal(data['fold_ids'], folds) and data['transport_ids'].tolist() == ids, 'OOF alignment differs')
        predictions = {name: np.array(data[name]) for name in NAMES}
    require(np.array_equal(predictions['verifier'], p), 'Raw verifier probabilities changed')
    choices = aggregate['selection_decisions']
    for name, digest in identity['selection_cache_sha256'].items():
        require(file_hash(historical / name) == digest, 'Historical selection cache changed')
    outer = cache_winners(historical / 'selection_terminal_outer.json')
    for f, choice in enumerate(choices):
        require(choice['terminal_outer_layer'] == outer[f], 'Incorrect outer terminal selection')
        for i, layer in enumerate(choice['terminal_inner_layers']):
            require(layer == cache_winners(historical / f'selection_stack_outer{f}_inner{i}_terminal.json')[0], 'Incorrect nested terminal selection')
    receipts = {r['path']: r for r in json.loads(input_paths['activation_receipts'].read_text())['files']}
    for row in rows:
        path = semantic / 'activations' / Path(row['terminal_path']).name
        require(file_hash(path) == receipts[row['terminal_path']]['sha256'], 'Terminal activation receipt mismatch')
    layers = {}
    def layer(index):
        if index not in layers:
            layers[index] = np.asarray([np.load(semantic / 'activations' / Path(r['terminal_path']).name, mmap_mode='r', allow_pickle=False)[index]
                                        for r in rows], dtype=np.float32)
        return layers[index]
    with threadpool_limits(limits=2):
        recomputed = recompute(y, predictions, folds)
        metric_error = compare_tree(aggregate['results'], recomputed)
        refit, evidence = direct_refits(p, y, splits, choices, layer)
    prediction_error = compare_tree(predictions, refit, tolerance=1e-10)
    feature_error = 0.
    for f, split in enumerate(splits):
        fold_path = evaluation / f'private/fold_{f}.npz'
        receipt = json.loads((evaluation / f'private/fold_{f}.json').read_text())
        require(receipt['identity_sha256'] == run['identity_sha256'] and receipt['npz_sha256'] == file_hash(fold_path), 'Fold evidence receipt mismatch')
        with np.load(fold_path, allow_pickle=False) as data:
            require(np.array_equal(data['train_idx'], split['train_idx']) and np.array_equal(data['test_idx'], split['test_idx']), 'Fold evidence partition mismatch')
            for name in NAMES:
                require(np.array_equal(data[name], predictions[name][split['test_idx']]), 'Fold/full predictions differ')
            feature_error = max(feature_error, compare_tree({k: data[k] for k in evidence[f]}, evidence[f], 1e-10))
    with np.load(input_paths['historical_temporal_predictions'], allow_pickle=False) as data:
        historical_error = max(abs(rank_auc(y[folds == f], data['terminal'][folds == f]) - rank_auc(y[folds == f], predictions['terminal'][folds == f])) for f in range(5))
    require(historical_error <= 1e-12, 'Historical terminal reproduction failed')
    receipt = {'status': 'passed', 'verified_utc': datetime.now(timezone.utc).isoformat(),
               'n': 1436, 'n_tc': 190, 'n_fc': 1246, 'folds_independently_reconstructed': True,
               'all_25_terminal_and_10_meta_models_directly_refit': True,
               'max_metric_error': metric_error, 'max_direct_refit_prediction_error': prediction_error,
               'max_direct_refit_feature_error': feature_error, 'historical_terminal_max_fold_auc_error': historical_error,
               'aggregate_sha256': file_hash(evaluation / 'aggregate_results.json'),
               'predictions_sha256': file_hash(evaluation / 'private/oof_predictions.npz'),
               'verification_source_sha256': file_hash(__file__)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')
    args.output.chmod(0o600)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
