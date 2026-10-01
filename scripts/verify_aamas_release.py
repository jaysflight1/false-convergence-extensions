"""Verify published follow-up hashes and aggregate arithmetic, without private data."""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/aamas_2027'

def load(name):
    return json.loads((BASE / name).read_text())

def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12), (a, b)

def main():
    manifest = load('RELEASE_MANIFEST.json')
    for relative, expected in manifest['sha256'].items():
        path = ROOT / relative
        assert path.is_file(), relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative
    for row in load('PUBLICATION_TRANSFORMATIONS.json')['files']:
        p = BASE / row['release_path']
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row['release_sha256']
    op = load('operating_points/aggregate_results.json')
    assert (op['n'], op['TC'], op['FC']) == (1436, 190, 1246)
    assert sum(f['n'] for f in op['folds']) == op['n']
    assert sum(f['TC'] for f in op['folds']) == op['TC']
    for name, metrics in op['metrics'].items():
        for budget in (10, 25, 50):
            for direction in ('retain', 'flag'):
                pre = f'{direction}_{budget}pct/'
                n, tc, fc = (metrics[pre+x]['estimate'] for x in ('selected_n', 'selected_TC', 'selected_FC'))
                close(n, tc+fc)
                close(metrics[pre+'actual_budget']['estimate'], n/op['n'])
                metric = 'correctness' if direction == 'retain' else 'FC_precision'
                close(metrics[pre+metric]['estimate'], (tc if direction == 'retain' else fc)/n)
        for metric in ('mean_fold_auroc', 'mean_fold_ap_TC', 'mean_fold_ap_FC'):
            key = {'mean_fold_auroc':'AUROC','mean_fold_ap_TC':'AP_TC','mean_fold_ap_FC':'AP_FC'}[metric]
            close(metrics[metric]['estimate'], sum(f['scores'][name][key] for f in op['folds'])/5)
    ua = load('unchanged_answer/aggregate_results_single_line.json')
    assert (ua['n'], ua['TC'], ua['FC']) == (412, 42, 370)
    assert sum(f['n'] for f in ua['results']['folds']) == ua['n']
    assert sum(f['TC'] for f in ua['results']['folds']) == ua['TC']
    for metric in ('initial_auroc','terminal_auroc','delta_auroc'):
        close(ua['results']['mean_fold_'+metric],sum(f[metric] for f in ua['results']['folds'])/5)
    for f in ua['results']['folds']:
        close(f['delta_auroc'], f['terminal_auroc']-f['initial_auroc'])
    nc=load('nonconverged/aggregate_results.json')
    assert (nc['n'],nc['correct'],nc['incorrect']) == (679,55,624)
    close(nc['mean_fold_auroc'],sum(f['auroc'] for f in nc['folds'])/5)
    assert nc['max_rounds_fixed_oof_subgroup']['n'] + nc['judge_parse_failed_fixed_oof_subgroup']['n'] == 679
    ra=load('replay_anchors/aggregate_results.json')
    assert (ra['baseline_n'],ra['baseline_tc'],ra['baseline_fc']) == (1436,190,1246)
    assert (ra['assigned_sources'],ra['assigned_replays']) == (1235,3705)
    for key,n in [('corrected_minus_style_only',1234),('corrected_minus_wrong_changed_matched',1103)]:
        row=ra['primary_all_assigned_projection_valid'][key]
        assert row['n_source_pairs']==n and row['bootstrap_resamples']==5000
        assert row['ci_95'][0] < row['ci_95'][1]
        assert ra['common_original_baseline_sensitivity']['primary_all_assigned_projection_valid'][key]['n_source_pairs']==n
    assert ra['common_original_baseline_sensitivity']['baseline_n']==1435
    provenance=load('provenance/summary.json')
    grades=provenance['grade_transitions']
    counts=grades['transition_counts']
    assert sum(counts.values())==grades['paired_grades']==2032
    assert counts['incorrect_to_correct']==82 and counts['correct_to_incorrect']==35
    close(grades['accuracy_difference'],(82-35)/2032)
    rewrites=provenance['rewrite_controls']
    assert rewrites['source_count']==1235 and rewrites['manifest_rows']==3705
    assert rewrites['conditions']['style_only']['checks']['exact_scaffold_style_microedit']==1235
    assert rewrites['runtime_input_coverage']['unique_condition_keys']==2256
    print(json.dumps({'status':'passed','hashed_files':len(manifest['sha256']),
        'scope':'Public file integrity, cohort counts, fixed-budget count arithmetic and fold means. Private-data verification is documented in analysis receipts.'},indent=2))

if __name__ == '__main__':
    main()
