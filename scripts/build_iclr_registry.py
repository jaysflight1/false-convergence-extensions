"""Build an ICLR claim index from the released aggregate summaries."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build(root=ROOT):
    old=json.loads((root/'results/iab_2026/claim_registry.json').read_text())
    entries=[{'claim_id':c['claim_id'],'result_path':'results/iab_2026/'+c['result_path'],'code_path':c['code_path'],'scope':'Existing result; see original IAB registry and reproduction guide.'} for c in old['claims']]
    for file,code,stage in [('fair_temporal','temporal','fair'),('strict_stacking','temporal','stack'),('lexical_baselines','lexical',''),('auc_selected_temporal_sensitivity','temporal','auc_sensitivity'),('runtime_stratified_diagnostic','runtime_diagnostic','')]:
        entries.append({'claim_id':file,'result_path':f'experiments/iclr_2027_cpu_revision/{file}.json','code_path':f'src/iclr_cpu/{code}.py','command':f'python -m src.iclr_cpu.{code} {stage}'.strip(),'paper_location':'Results4.2 and/or additional CPU controls appendix','scope':'Requires authorized private inputs.'})
    entries.extend([
      {'claim_id':'reasoning_verifier','result_path':'experiments/iclr_2027_reasoning_verifier_analysis/aggregate_results.json','code_path':'src/iclr_reasoning_analysis/evaluation.py','command':'python -m scripts.reproduce_verifier --input-manifest PRIVATE_INPUTS.json --output NEW_PRIVATE_RUN','paper_location':'Introduction; Methods; Results4.2; Discussion; Conclusion; verifier appendix','scope':'All five planned contrasts retained.'},
      {'claim_id':'grading_census','result_path':'results/iclr_2027/grading_audit/summary.json','code_path':'results/iclr_2027/grading_audit/code/export_content_free_audit.py','command':'python results/iclr_2027/grading_audit/code/export_content_free_audit.py verify --release results/iclr_2027/grading_audit','scope':'2115 randomized content-free rows and six correction summaries.'}])
    for e in entries:
        for k in ['result','code']:e[k+'_sha256']=sha(root/e[k+'_path'])
    return {'schema_version':1,'scope':'Existing principal results and approved ICLR additions. No new model calls.','claims':entries}
if __name__=='__main__':(ROOT/'results/iclr_2027/claim_registry.json').write_text(json.dumps(build(),indent=2)+'\n')
