"""Local-only verifier evaluation; never contacts APIs or reads benchmark text."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.iclr_cpu.splits import nested_splits
from src.iclr_semantic import evaluation as base
from src.iclr_semantic.verify_results import COHORT_SHA256, SPLIT_SHA256

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'local_analysis/iclr_2027_reasoning_20260924'
PROTOCOL = ROOT / 'experiments/iclr_2027_reasoning_verifier_analysis/FROZEN_PROTOCOL.json'
ANALYSIS_FREEZE = WORK / 'analysis_pre_comparison_freeze_v2.json'
NAMES = ('verifier', 'terminal', 'verifier_only_stack', 'verifier_terminal_stack')
CONTRASTS = (
    ('primary_terminal_increment', 'verifier_terminal_stack', 'verifier_only_stack'),
    ('terminal_minus_raw_verifier', 'terminal', 'verifier'),
    ('stack_minus_terminal', 'verifier_terminal_stack', 'terminal'),
    ('calibrated_minus_raw_verifier', 'verifier_only_stack', 'verifier'),
    ('stack_minus_raw_verifier', 'verifier_terminal_stack', 'verifier'))
SEED = 20260824
BOOTSTRAP_SEED = 20370924


def validate_probabilities(p, n):
    p = np.asarray(p)
    if p.shape != (n,) or p.dtype.kind not in 'fiu' or not np.isfinite(p).all():
        raise ValueError('Verifier probabilities have invalid dimensions or values')
    if np.any(p < 0) or np.any(p > 1):
        raise ValueError('Verifier probability outside [0,1]')
    return p.astype(np.float64)


def logits(p):
    p = validate_probabilities(p, len(p))
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(clipped) - np.log1p(-clipped)


def normalized_fixed_scores(raw_logits, train, test):
    if set(train) & set(test):
        raise ValueError('Verifier normalization training/test overlap')
    return base.normalize_scores(raw_logits[train], raw_logits[test])


def fit_outer_fold(p, y, split, terminal_layer, outer_layer, inner_layers, fold):
    """Every label-fit sees outer-training labels only; stores cross-fit evidence."""
    train, test = np.asarray(split['train_idx']), np.asarray(split['test_idx'])
    if set(train) & set(test) or len(inner_layers) != len(split['inner_splits']):
        raise ValueError('Invalid fitting partition or selection count')
    p = validate_probabilities(p, len(y))
    raw = logits(p)
    cross_v, cross_t = np.full(len(y), np.nan), np.full(len(y), np.nan)
    seen = []
    for i, (fit, valid) in enumerate(split['inner_splits']):
        fit, valid = np.asarray(fit), np.asarray(valid)
        if set(fit) & set(valid) or set(fit) | set(valid) != set(train):
            raise ValueError('Invalid cross-fit partition')
        seen.extend(valid)
        cross_v[valid] = normalized_fixed_scores(raw, fit, valid)
        cross_t[valid] = base.terminal_scores(terminal_layer(inner_layers[i]), y,
                                             fit, valid, SEED + i, normalize=True)
    if sorted(seen) != sorted(train.tolist()):
        raise ValueError('Cross-fit validation coverage is not exactly once')
    test_v = normalized_fixed_scores(raw, train, test)
    x = terminal_layer(outer_layer)
    terminal = base.terminal_scores(x, y, train, test, SEED + fold)
    test_t = base.terminal_scores(x, y, train, test, SEED + fold, normalize=True)
    result = {'verifier': p[test], 'terminal': terminal}
    decision = {'terminal_outer_layer': int(outer_layer),
                'terminal_inner_layers': list(map(int, inner_layers)), 'meta': {}}
    for name, xtr, xte in (
        ('verifier_only_stack', cross_v[train, None], test_v[:, None]),
        ('verifier_terminal_stack', np.column_stack([cross_v[train], cross_t[train]]),
         np.column_stack([test_v, test_t]))):
        if not np.isfinite(xtr).all() or not np.isfinite(xte).all():
            raise ValueError('Missing or nonfinite meta features')
        model = base.checked_fit(base.logistic(1., SEED + fold), xtr, y[train])
        result[name] = model.decision_function(xte)
        decision['meta'][name] = {'coef': model.coef_.tolist(),
                                  'intercept': model.intercept_.tolist()}
    if any(values.shape != (len(test),) or not np.isfinite(values).all()
           for values in result.values()):
        raise ValueError('Invalid outer predictions')
    evidence = {'train_idx': train, 'test_idx': test,
                'crossfit_verifier': cross_v[train], 'crossfit_terminal': cross_t[train],
                'test_normalized_verifier': test_v, 'test_normalized_terminal': test_t}
    return result, decision, evidence


def metrics(y, predictions, folds, draws=2000, seed=BOOTSTRAP_SEED):
    if set(predictions) != set(NAMES) or set(np.unique(folds)) != set(range(5)):
        raise ValueError('Unexpected prediction names or folds')
    if any(v.shape != y.shape or not np.isfinite(v).all() for v in predictions.values()):
        raise ValueError('Invalid metric prediction coverage')
    indices = [np.flatnonzero(folds == f) for f in range(5)]
    fold_auc = {name: [float(roc_auc_score(y[ix], scores[ix])) for ix in indices]
                for name, scores in predictions.items()}
    means = {name: float(np.mean(values)) for name, values in fold_auc.items()}
    rng = np.random.default_rng(seed)
    samples, invalid = {name: [] for name in predictions}, 0
    for _ in range(draws):
        drawn = [rng.choice(ix, len(ix), replace=True) for ix in indices]
        if any(np.unique(y[ix]).size != 2 for ix in drawn):
            invalid += 1
            continue
        for name, scores in predictions.items():
            samples[name].append(float(np.mean([roc_auc_score(y[ix], scores[ix]) for ix in drawn])))
    if not samples[NAMES[0]]:
        raise ValueError('No valid bootstrap draws')
    contrasts = {}
    for name, left, right in CONTRASTS:
        values = np.asarray(samples[left]) - samples[right]
        contrasts[name] = {'estimate': means[left] - means[right],
                           'fold_differences': (np.asarray(fold_auc[left]) - fold_auc[right]).tolist(),
                           'ci_low': float(np.quantile(values, .025)),
                           'ci_high': float(np.quantile(values, .975))}
    return {'macro_mean_fold_auroc': means, 'fold_aurocs': fold_auc,
            'contrasts': contrasts, 'bootstrap_valid': len(samples[NAMES[0]]),
            'bootstrap_invalid': invalid}


def validate_collection(collection, mapping_path, approved_inputs, rows):
    """Bind probabilities to approved original case order without reading text."""
    collection = Path(collection)
    manifest = json.loads((collection / 'manifest.json').read_text())
    mapping = json.loads(Path(mapping_path).read_text())
    mapped_rows = mapping['rows']
    ids = np.asarray([r['transport_id'] for r in mapped_rows], dtype=str)
    if ([r['run_id'] for r in mapped_rows] != [r['run_id'] for r in rows] or
            len(set(ids)) != len(rows) or any(v in {'', 'None'} for v in ids)):
        raise ValueError('Verifier mapping does not match historical cohort')
    if (manifest.get('status') != 'complete' or manifest.get('n') != len(rows)
            or manifest.get('incomplete_count') != 0):
        raise ValueError('Verifier collection incomplete; primary analysis requires all cases')
    score_path = collection / 'verifier_scores.npz'
    expected = {'scores_sha256': base.file_hash(score_path),
                'mapping_sha256': base.file_hash(mapping_path),
                'input_sha256': base.file_hash(approved_inputs)}
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError('Collection checksum or original-input binding mismatch')
    config = manifest.get('model_config', {})
    if not all(config.get(k) is not None for k in ('model', 'reasoning', 'max_output_tokens', 'prompt_sha256')):
        raise ValueError('Collector model configuration incomplete')
    if any(k not in manifest for k in ('failures', 'retries', 'usage')):
        raise ValueError('Collector failure, retry or usage accounting absent')
    with np.load(score_path, allow_pickle=False) as data:
        if set(data.files) != {'transport_ids', 'probabilities'}:
            raise ValueError('Unexpected collection score fields')
        if data['transport_ids'].dtype.kind not in 'US' or not np.array_equal(data['transport_ids'], ids):
            raise ValueError('Verifier scores not in exact original transport order')
        probabilities = validate_probabilities(data['probabilities'], len(rows))
    return probabilities, ids, manifest


def safe_collector_summary(manifest):
    """Whitelist aggregate fields; detailed failure/retry receipts stay private."""
    config = manifest['model_config']
    def count(value):
        if isinstance(value, (list, dict)):
            return len(value)
        if isinstance(value, (int, float)) and np.isfinite(value) and value >= 0:
            return int(value)
        raise ValueError('Collector count cannot be safely summarized')
    usage = manifest['usage']
    if not isinstance(usage, dict):
        raise ValueError('Collector usage must be an aggregate dictionary')
    result = {'model_config': {k: config[k] for k in
                             ('model', 'reasoning', 'max_output_tokens', 'retry_max_output_tokens',
                              'prompt_sha256', 'tools', 'truncation', 'store', 'service_tier') if k in config},
            'usage': {k: v for k, v in usage.items() if k in
                      ('input_tokens', 'output_tokens', 'reasoning_tokens', 'cached_input_tokens',
                       'total_tokens', 'estimated_cost_usd', 'requests', 'completed_requests',
                       'request_attempts', 'usage_cost_upper_usd', 'unknown_usage_requests')
                      and isinstance(v, (int, float)) and np.isfinite(v)},
            'failure_attempt_count': count(manifest['failures']),
            'retry_attempt_count': count(manifest['retries']), 'incomplete_count': manifest['incomplete_count']}
    if 'completion_amendment' in manifest:
        amendment = manifest['completion_amendment']
        result['completion_amendment'] = {
            'extra_max_output_tokens': amendment['additional_max_output_tokens'],
            'completed_before_amendment': amendment['research_cases_complete_at_amendment'],
            'amended_case_count': amendment['amended_case_count'],
            'scientific_analysis_protocol_changed': amendment['scientific_analysis_protocol_changed'],
            'amendment_sha256': amendment['amendment_sha256']}
    return result


def validate_completion_amendment(collection, manifest, parent_identity,
                                  amendment_path=None, resume_source=None):
    """Verify the technical third-tier receipt without opening individual outputs."""
    collection = Path(collection)
    amendment_path = amendment_path or ROOT / 'experiments/iclr_2027_reasoning_verifier/COMPLETION_AMENDMENT_V2.json'
    resume_source = resume_source or ROOT / 'src/iclr_reasoning_collector/resume_v2.py'
    receipt_path = collection / 'completion_amendment_identity.json'
    public = json.loads(Path(amendment_path).read_text())
    receipt = json.loads(receipt_path.read_text())
    wrapper_identity = receipt['identity']
    bound = manifest.get('completion_amendment')
    if not isinstance(bound, dict):
        raise ValueError('Final manifest omits the technical completion amendment')
    required = {'additional_max_output_tokens': 32768, 'research_cases_complete_at_amendment': 890,
                'scientific_analysis_protocol_changed': False}
    if any(public.get(k) != v or bound.get(k) != v for k, v in required.items()):
        raise ValueError('Completion amendment scope or disclosure differs')
    if public.get('completion_attempts_per_case') != 3 or public.get('total_usage_cap_usd') != 95:
        raise ValueError('Completion amendment attempts or spending bound changed')
    expected = {'amendment_sha256': base.file_hash(amendment_path),
                'source_sha256': base.file_hash(resume_source),
                'parent_identity_sha256': base.json_hash(parent_identity)}
    if any(bound.get(k) != v or wrapper_identity.get(k) != v for k, v in expected.items()):
        raise ValueError('Completion amendment source, public record or parent binding mismatch')
    if (receipt.get('identity_sha256') != base.json_hash(wrapper_identity)
            or bound.get('identity_sha256') != receipt['identity_sha256']
            or bound.get('identity_file_sha256') != base.file_hash(receipt_path)
            or wrapper_identity.get('parent_identity_file_sha256') != base.file_hash(collection / 'identity.json')):
        raise ValueError('Completion amendment identity receipt mismatch')
    for public_key, parent_key in [('original_protocol_sha256', 'protocol_sha256'),
                                   ('original_prompt_sha256', 'prompt_sha256'),
                                   ('original_collector_source_sha256', 'source_sha256')]:
        if public.get(public_key) != parent_identity[parent_key]:
            raise ValueError('Completion amendment changed original collector identity')
    if (public.get('parent_identity_sha256') != expected['parent_identity_sha256']
            or bound.get('preserved_pre_amendment_items') != 892
            or bound.get('pre_amendment_item_hashes_preserved') is not True):
        raise ValueError('Completion amendment does not preserve original completed items')
    count = bound.get('amended_case_count')
    if type(count) is not int or not 1 <= count <= 1436 - 890:
        raise ValueError('Invalid final third-tier case count')
    return {**expected, 'identity_sha256': receipt['identity_sha256'],
            'identity_file_sha256': base.file_hash(receipt_path), **required,
            'amended_case_count': count}


def load_inputs(collection):
    old = ROOT / 'local_analysis/iclr_2027_cpu_20260915'
    semantic = ROOT / 'local_analysis/iclr_2027_semantic_20260923'
    private = old / 'private'
    input_paths = {
        'cohort': private / 'temporal_rows.json',
        'mapping': semantic / 'export/private/mapping.json',
        'activation_receipts': private / 'activation_receipts.json',
        'historical_manifest': old / 'run_manifest.json',
        'historical_temporal_predictions': private / 'fair_temporal_oof.npz'}
    verified_path = semantic / 'private/independent_verification.json'
    verified = json.loads(verified_path.read_text())
    digests = {k: base.file_hash(p) for k, p in input_paths.items()}
    if verified['status'] != 'passed' or any(verified['verified_file_sha256'].get(k) != v for k, v in digests.items()):
        raise ValueError('Historical inputs differ from independent verification')
    rows = json.loads(input_paths['cohort'].read_text())
    y = np.asarray([r['label'] for r in rows], dtype=np.int8)
    groups = np.asarray([r['question_id'] for r in rows])
    cohort_hash = base.json_hash([[r['run_id'], r['question_id'], r['label'], r['final_round']] for r in rows])
    if len(rows) != 1436 or int(y.sum()) != 190 or len(set(groups)) != len(rows) or cohort_hash != COHORT_SHA256:
        raise ValueError('Wrong audited cohort')
    splits = nested_splits(y, groups)
    base.validate_splits(y, groups, splits)
    if base.json_hash(splits) != SPLIT_SHA256:
        raise ValueError('Historical folds changed')
    runtime = base.runtime_identity()
    expected_runtime = json.loads(input_paths['historical_manifest'].read_text())['packages']
    if any(runtime[k] != expected_runtime[k] for k in ('numpy', 'scipy', 'scikit-learn')):
        raise ValueError('Historical selections require identical numerical runtime')
    outer, inner, cache_hashes = base.load_historical_selections(rows, y, groups, splits, private)
    arrays = base.TerminalArrays(rows, semantic / 'activations', json.loads(input_paths['activation_receipts'].read_text()))
    activation_hash = arrays.validate()
    p, ids, manifest = validate_collection(collection, input_paths['mapping'], semantic / 'export/remote/inputs.jsonl', rows)
    collector_receipt = json.loads((Path(collection) / 'identity.json').read_text())
    collector_identity = collector_receipt['identity']
    if (collector_receipt['identity_sha256'] != base.json_hash(collector_identity)
            or manifest['identity_sha256'] != collector_receipt['identity_sha256']
            or collector_identity['model_config'] != manifest['model_config']):
        raise ValueError('Collector identity or model configuration mismatch')
    collector_sources = {
        'protocol_sha256': ROOT / 'experiments/iclr_2027_reasoning_verifier/FROZEN_PROTOCOL.json',
        'prompt_sha256': ROOT / 'experiments/iclr_2027_reasoning_verifier/PROMPT.txt',
        'source_sha256': ROOT / 'src/iclr_reasoning_collector/collect.py'}
    if any(collector_identity[k] != base.file_hash(path) for k, path in collector_sources.items()):
        raise ValueError('Collector frozen protocol, prompt or source changed')
    if (collector_identity['input_sha256'] != manifest['input_sha256']
            or collector_identity['mapping_sha256'] != manifest['mapping_sha256']
            or collector_identity['transport_order_sha256'] != base.json_hash(ids.tolist())):
        raise ValueError('Collector input identity differs from final manifest')
    completion_amendment = validate_completion_amendment(collection, manifest, collector_identity)
    fold_ids = np.full(len(y), -1, dtype=np.int8)
    for f, split in enumerate(splits):
        fold_ids[split['test_idx']] = f
    with np.load(input_paths['historical_temporal_predictions'], allow_pickle=False) as data:
        if not np.array_equal(data['y'], y) or not np.array_equal(data['fold_ids'], fold_ids):
            raise ValueError('Historical terminal comparator misaligned')
        previous_terminal = np.array(data['terminal'])
    identity = {'protocol_sha256': base.file_hash(PROTOCOL), 'runtime': runtime,
                'cohort_sha256': cohort_hash, 'split_sha256': base.json_hash(splits),
                'activation_identity_sha256': activation_hash, 'selection_cache_sha256': cache_hashes,
                'inputs': digests, 'original_verification_sha256': base.file_hash(verified_path),
                'collection_manifest_sha256': base.file_hash(Path(collection) / 'manifest.json'),
                'collection_identity_sha256': base.file_hash(Path(collection) / 'identity.json'),
                'completion_amendment': completion_amendment,
                'collection_scores_sha256': base.file_hash(Path(collection) / 'verifier_scores.npz'),
                'sources': {str(path.relative_to(ROOT)): base.file_hash(path) for path in
                            (Path(__file__), ROOT / 'src/iclr_semantic/evaluation.py',
                             ROOT / 'src/iclr_cpu/splits.py')}, 'threads': 2}
    return rows, y, p, ids, splits, fold_ids, arrays, outer, inner, previous_terminal, manifest, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, default=WORK / 'collection')
    parser.add_argument('--output', type=Path, default=WORK / 'analysis')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if output != (WORK / 'analysis').resolve():
        raise ValueError('This frozen run writes only its dedicated analysis directory')
    protocol = json.loads(PROTOCOL.read_text())
    if protocol['predictions'] != list(NAMES) or protocol['contrasts'] != [list(v) for v in CONTRASTS]:
        raise ValueError('Protocol and implementation disagree')
    freeze_path = ANALYSIS_FREEZE
    freeze = json.loads(freeze_path.read_text())
    if (freeze['status'] != 'frozen_before_scientific_comparison'
            or freeze['original_analysis_freeze_sha256'] != base.file_hash(WORK / 'analysis_pre_run_freeze.json')
            or any(base.file_hash(ROOT / name) != value for name, value in freeze['files'].items())):
        raise ValueError('Technical pre-comparison protocol/source freeze differs')
    (rows, y, p, ids, splits, folds, arrays, outer, inner, old_terminal, manifest, identity) = load_inputs(args.collection)
    identity['pre_run_freeze_sha256'] = base.file_hash(freeze_path)
    if args.validate_only:
        print(json.dumps({'status': 'validated_no_fitting', 'n': len(y), 'identity_sha256': base.json_hash(identity)}))
        return
    signature = base.ensure_run_identity(output, identity)
    base.atomic_json(output / 'private/splits.json', splits)
    predictions = {name: np.full(len(y), np.nan) for name in NAMES}
    decisions, started = [], time.monotonic()
    with threadpool_limits(limits=2):
        for f, split in enumerate(splits):
            # Fresh deterministic refits are cheap; never reuse unverified partial scores.
            values, decision, evidence = fit_outer_fold(p, y, split, arrays.layer, outer[f], inner[f], f)
            path = output / f'private/fold_{f}.npz'
            base.atomic_npz(path, **values, **evidence)
            base.atomic_json(output / f'private/fold_{f}.json',
                             {'identity_sha256': signature, 'npz_sha256': base.file_hash(path), 'decision': decision})
            for name in NAMES:
                predictions[name][split['test_idx']] = values[name]
            decisions.append(decision)
            base.atomic_json(output / 'progress.json', {'status': 'partial', 'complete_outer_folds': f + 1})
            print(json.dumps({'phase': 'verifier_analysis_fold_complete', 'fold': f}), flush=True)
        old_aucs, new_aucs = base.fold_aurocs(y, old_terminal, folds), base.fold_aurocs(y, predictions['terminal'], folds)
        reproduction_error = float(np.max(np.abs(np.asarray(old_aucs) - new_aucs)))
        if reproduction_error > 1e-12:
            raise ValueError('Terminal AUROC does not reproduce original result')
        results = metrics(y, predictions, folds)
    base.atomic_npz(output / 'private/oof_predictions.npz', **predictions, y=y, fold_ids=folds, transport_ids=ids)
    aggregate = {'status': 'complete', 'n': len(y), 'n_tc': int(y.sum()), 'n_fc': int(len(y) - y.sum()),
                 'identity_sha256': signature, 'protocol': protocol, 'results': results,
                 'selection_decisions': decisions, 'terminal_reproduction_max_fold_auroc_error': reproduction_error,
                 'collector_summary': safe_collector_summary(manifest),
                 'elapsed_seconds': time.monotonic() - started,
                 'completed_utc': datetime.now(timezone.utc).isoformat(),
                 'uncertainty_scope': protocol['uncertainty']['method'],
                 'availability': 'Aggregate only; case identifiers, labels, scores, text and outputs remain private.'}
    base.atomic_json(output / 'aggregate_results.json', aggregate)
    base.atomic_json(output / 'progress.json', {'status': 'complete', 'aggregate_sha256': base.file_hash(output / 'aggregate_results.json')})
    print(json.dumps({'status': 'complete', 'n': len(y), 'seconds': aggregate['elapsed_seconds']}))


if __name__ == '__main__':
    main()
