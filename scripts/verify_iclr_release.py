"""Check public hashes, counts and arithmetic; standard library, no network."""
import copy,hashlib,json,math,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def require(c,m):
    if not c:raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):require(math.isfinite(a) and math.isfinite(b) and abs(a-b)<1e-12,'Aggregate arithmetic mismatch')
def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
def without_paths(value, paths):
    value = copy.deepcopy(value)
    for path in paths:
        current = value
        for part in path[:-1]: current = current[part]
        current.pop(path[-1])
    return value
def numeric_leaves(value, path=()):
    if isinstance(value, dict):
        return [item for key, child in sorted(value.items()) for item in numeric_leaves(child, path + (key,))]
    if isinstance(value, list):
        return [item for index, child in enumerate(value) for item in numeric_leaves(child, path + (index,))]
    return [{'path': list(path), 'value': value}] if isinstance(value, (int, float, bool)) else []
def validate_publication_payload(value, record):
    require(canonical_sha(without_paths(value, record['changed_json_paths'])) == record['unchanged_json_payload_sha256'],
            'Publication scientific payload changed')
    require(canonical_sha(numeric_leaves(value)) == record['numeric_leaves_sha256'],
            'Publication numerical values changed')
def verify_publication_records(root):
    records = json.loads((root/'results/iclr_2027/PUBLICATION_TRANSFORMATIONS.json').read_text())['files']
    for record in records:
        path = root/record['file']
        require(sha(path) == record['publication_sha256'], 'Publication digest mismatch')
        validate_publication_payload(json.loads(path.read_text()), record)
    return {record['file']: record for record in records}

def verify(root=ROOT):
    publications = verify_publication_records(root)
    registry=json.loads((root/'results/iclr_2027/claim_registry.json').read_text())
    for e in registry['claims']:
        for k in ['result','code']:require(sha(root/e[k+'_path'])==e[k+'_sha256'],'Registry digest mismatch')
    for e in json.loads((root/'results/iclr_2027/RELEASE_PROVENANCE.json').read_text())['files']:
        require(sha(root/e['file'])==e['release_sha256'],'Adaptation digest mismatch')
    for name in ['fair_temporal','strict_stacking','lexical_baselines','auc_selected_temporal_sensitivity']:
        v=json.loads((root/f'experiments/iclr_2027_cpu_revision/{name}.json').read_text());r=v['results']
        require(v['status']=='complete','Incomplete result')
        for k,folds in r['fold_aurocs'].items():
            require(len(folds)==5,'Five folds required');close(sum(folds)/5,r['macro_mean_fold_auroc'][k])
        delta=r['paired_difference'];close(sum(delta['fold_delta_aurocs'])/5,delta['estimate_macro_mean_fold_delta_auroc'])
    p=root/'experiments/iclr_2027_reasoning_verifier_analysis';v=json.loads((p/'aggregate_results.json').read_text());r=v['results']
    require((v['n'],v['n_tc'],v['n_fc'])==(1436,190,1246),'Verifier census mismatch')
    for k,folds in r['fold_aurocs'].items():close(sum(folds)/5,r['macro_mean_fold_auroc'][k])
    for name,left,right in v['protocol']['contrasts']:close(r['contrasts'][name]['estimate'],r['macro_mean_fold_auroc'][left]-r['macro_mean_fold_auroc'][right])
    check=json.loads((p/'VERIFICATION_SUMMARY.json').read_text())
    publication=publications['experiments/iclr_2027_reasoning_verifier_analysis/aggregate_results.json']
    require(check['status']=='passed' and check['aggregate_sha256']==publication['historical_source_sha256'],'Historical receipt mismatch')
    census=root/'results/iclr_2027/grading_audit'
    subprocess.run([sys.executable,'-B',str(census/'code/export_content_free_audit.py'),'verify','--release',str(census)],check=True)
    return {'status':'passed','claims':len(registry['claims']),'scope':'Public hashes, counts and aggregate arithmetic. Private prediction/refit checks remain in historical receipts.'}
if __name__=='__main__':print(json.dumps(verify(),indent=2))
