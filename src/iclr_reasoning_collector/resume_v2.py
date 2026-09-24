"""Explicit technical completion amendment; original collection source is immutable.

The additional generation is permitted only after both original token limits
were exhausted. Completed scores are never regenerated. No scientific labels
or performance results are loaded, and importing this module makes no calls.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import time
import numpy as np

from src.iclr_reasoning_collector import collect as original

AMENDMENT_PATH=original.PUBLIC/'COMPLETION_AMENDMENT_V2.json'
CAPS=(4096,8192,32768)
PERMANENT_CODES={'insufficient_quota','credit_balance_exhausted','organization_spend_limit_exceeded',
                 'project_spend_limit_exceeded','organization_usage_limit_exceeded'}


def check(value,reason):
    if not value:raise original.StopCollection(reason)


def read(path):return json.loads(Path(path).read_text())


def history(budget,case,parent_hash):
    """Verify durable original/amended lineage without dispatching anything."""
    with budget.lock:
        rows={k:dict(r) for k,r in budget.state['requests'].items() if r['case_id']==case}
    if not rows:return [],[],0
    indexed={}
    for token,r in rows.items():
        check(r['status'] in ('metered','unknown_usage'),'prior_unsettled_attempt_requires_review')
        try:g,t=map(int,r['attempt'].split(':'))
        except (ValueError,AttributeError):raise original.StopCollection('invalid_prior_attempt_index') from None
        check(g in (0,1,2) and t in (0,1) and (g,t) not in indexed,'invalid_prior_attempt_index')
        check(r['output_token_cap']==CAPS[g],'prior_output_cap_mismatch')
        count=r['counted_input_tokens'];maximum=(count+1024)*original.INPUT_NANODOLLARS+CAPS[g]*original.OUTPUT_NANODOLLARS
        check(r['reserved_nanodollars']==maximum,'prior_reservation_mismatch')
        indexed[g,t]=(token,r)
    successful=[];responses=[];seen=set()
    for generation in range(max(g for g,_ in indexed)+1):
        check((generation,0) in indexed,'missing_prior_generation')
        token,r=indexed[generation,0];seen.add((generation,0))
        if r['status']=='unknown_usage':
            check(r['charged_upper_nanodollars']==r['reserved_nanodollars'],'prior_unknown_reservation_released')
            error_path=original.WORK/'errors'/f'{token}.json'
            check(error_path.exists(),'missing_prior_error_receipt')
            error=read(error_path)
            check(error.get('status_code') not in (400,401,403,404) and error.get('error_code') not in PERMANENT_CODES,
                  'prior_permanent_error_not_eligible')
            check((generation,1) in indexed,'unfinished_ambiguous_request_requires_review')
            token,r=indexed[generation,1];seen.add((generation,1))
        check(r['status']=='metered','prior_transport_retry_unresolved')
        attempt_path=original.WORK/'attempts'/f'{token}.json'
        check(attempt_path.exists(),'missing_prior_response_receipt')
        attempt=read(attempt_path);response=attempt['response']
        check(attempt['case_id']==case and attempt['identity_sha256']==parent_hash and
              attempt['completion_attempt']==generation and attempt['transport_attempt']==int(r['attempt'].split(':')[1]) and
              attempt['output_cap']==CAPS[generation],'prior_response_lineage_mismatch')
        check(response['id']==r['response_id'] and response['status']==r['response_status'] and response['usage']==r['usage'],
              'prior_ledger_response_mismatch')
        usage=response['usage'];ni,no=usage['input_tokens'],usage['output_tokens']
        check(type(ni) is int and type(no) is int and 0<=ni<=r['counted_input_tokens']+1024 and 0<=no<=CAPS[generation],
              'prior_usage_exceeds_bounds')
        check(r['charged_upper_nanodollars']==ni*original.INPUT_NANODOLLARS+no*original.OUTPUT_NANODOLLARS,
              'prior_metered_charge_mismatch')
        successful.append(token);responses.append(response)
    check(seen==set(indexed),'extra_prior_transport_attempt')
    for response in responses[:-1]:
        check(response['status']=='incomplete' and response.get('incomplete_details',{}).get('reason')=='max_output_tokens',
              'prior_retry_not_token_limit_eligible')
    last=responses[-1]
    if last['status']=='completed':
        original.parse_probability(last)
        return successful,responses,len(responses)-1
    check(last['status']=='incomplete' and last.get('incomplete_details',{}).get('reason')=='max_output_tokens',
          'prior_failure_not_token_limit_eligible')
    return successful,responses,len(responses)


def snapshot_items(snapshot):
    """Root's frozen snapshot names exact .json files, not bare case IDs."""
    items={}
    for filename,digest in snapshot['items_sha256'].items():
        check(isinstance(filename,str) and re.fullmatch(r'[A-Za-z0-9_-]{1,100}\.json',filename) is not None,
              'unsafe_pre_amendment_snapshot_filename')
        case=filename[:-5]
        check(case not in items,'duplicate_pre_amendment_snapshot_case')
        items[case]=(filename,digest)
    return items


def validate_preserved_state(identity_record):
    ident=identity_record['identity'];work=original.WORK
    check(original.sha(work/'identity.json')==ident['parent_identity_file_sha256'],'original_identity_file_changed')
    check(original.sha(work/'pre_completion_amendment_snapshot.json')==ident['snapshot_sha256'] and
          original.sha(work/'pre_completion_amendment_budget_ledger.json')==ident['pre_amendment_ledger_sha256'] and
          original.sha(work/'pre_completion_amendment_pilot.json')==ident['pre_amendment_pilot_sha256'],
          'pre_amendment_evidence_changed')
    check(original.sha(work/'pilot.json')==ident['pre_amendment_pilot_sha256'],'original_pilot_changed')
    snapshot=read(work/'pre_completion_amendment_snapshot.json')
    check(all((work/'items'/filename).is_file() and original.sha(work/'items'/filename)==digest
              for filename,digest in snapshot_items(snapshot).values()),'completed_pre_amendment_score_changed')
    before=read(work/'pre_completion_amendment_budget_ledger.json')['requests']
    current=read(work/'budget_ledger.json')['requests']
    check(all(k in current and current[k]==r for k,r in before.items()),'original_request_ledger_changed')


def prepare_amendment(records,parent_identity):
    """Bind the already-saved pre-state before any amended request is possible."""
    amendment=read(AMENDMENT_PATH);parent_hash=original.jhash(parent_identity);work=original.WORK
    check(amendment['additional_max_output_tokens']==32768 and amendment['completion_attempts_per_case']==3 and
          amendment['transport_attempts_per_generation']==2 and amendment['total_usage_cap_usd']==95 and
          amendment['additional_request_timeout_seconds']==900 and amendment['scientific_analysis_protocol_changed'] is False,
          'completion_amendment_configuration_mismatch')
    check(amendment['parent_identity_sha256']==parent_hash and amendment['original_protocol_sha256']==parent_identity['protocol_sha256'] and
          amendment['original_prompt_sha256']==parent_identity['prompt_sha256'] and amendment['original_collector_source_sha256']==parent_identity['source_sha256'],
          'completion_amendment_parent_mismatch')
    snapshot_path=work/'pre_completion_amendment_snapshot.json';snapshot=read(snapshot_path)
    before_ledger_path=work/'pre_completion_amendment_budget_ledger.json';before=read(before_ledger_path)
    check(snapshot['parent_identity_sha256']==parent_hash and snapshot['amendment_sha256']==original.sha(AMENDMENT_PATH) and
          snapshot['ledger_sha256']==original.sha(before_ledger_path),'completion_snapshot_binding_mismatch')
    check(before['cap_nanodollars']==original.CAP_NANODOLLARS and
          all(r['status'] in ('metered','unknown_usage') for r in before['requests'].values()),'pre_amendment_unsettled_budget')
    check(read(work/'pre_completion_amendment_pilot.json')['status']=='passed','original_pilot_not_passed')
    real_ids={r['transport_id'] for r in records};saved=set(snapshot_items(snapshot))
    check(len(real_ids&saved)==amendment['research_cases_complete_at_amendment'] and
          saved-real_ids=={'synthetic_correct','synthetic_incorrect'} and
          len(saved-real_ids)==amendment['technical_synthetic_cases_complete_at_amendment'],
          'pre_amendment_completed_counts_mismatch')
    check(sum(r['charged_upper_nanodollars'] for r in before['requests'].values())/1e9==amendment['conservative_usage_upper_usd_at_amendment'],
          'pre_amendment_cost_mismatch')
    ident={'parent_identity_sha256':parent_hash,'parent_identity_file_sha256':original.sha(work/'identity.json'),
           'amendment_sha256':original.sha(AMENDMENT_PATH),'source_sha256':original.sha(__file__),
           'snapshot_sha256':original.sha(snapshot_path),'pre_amendment_ledger_sha256':original.sha(before_ledger_path),
           'pre_amendment_pilot_sha256':original.sha(work/'pre_completion_amendment_pilot.json')}
    path=work/'completion_amendment_identity.json'
    if path.exists():
        record=read(path)
        check(record['identity']==ident and record['identity_sha256']==original.jhash(ident),'completion_amendment_resume_identity_mismatch')
    else:
        # First amendment run: every existing completed score must be in the
        # saved pre-state; no paid work can have preceded this new identity.
        check({p.stem for p in (work/'items').glob('*.json')}==saved,'unbound_post_snapshot_score_exists')
        check(read(work/'budget_ledger.json')==before,'unbound_post_snapshot_request_exists')
        record={'identity':ident,'identity_sha256':original.jhash(ident),'frozen_utc':original.now()}
        # Validate histories before writing the amendment identity.
        budget=original.Budget(work/'budget_ledger.json')
        prior_cases={r['case_id'] for r in before['requests'].values()};unfinished=prior_cases-saved
        check(len(unfinished)==amendment['double_exhausted_cases_at_amendment'],'pre_amendment_unfinished_count_mismatch')
        for case in prior_cases:
            tokens,responses,next_generation=history(budget,case,parent_hash)
            if case in saved:
                item=read(work/'items'/f'{case}.json')
                check(item['identity_sha256']==parent_hash and item['status']=='complete' and
                      item['attempts']==tokens and original.jhash(item['response'])==original.jhash(responses[-1]) and
                      item['probability_correct']==original.parse_probability(item['response']) and
                      item['completion_retry']==next_generation,'pre_amendment_completed_lineage_mismatch')
            else:
                check(next_generation==2 and len(responses)==2 and all(r['status']=='incomplete' and
                      r.get('incomplete_details',{}).get('reason')=='max_output_tokens' for r in responses),
                      'pre_amendment_case_not_double_exhausted')
        validate_preserved_state(record)
        original.save(path,record)
    validate_preserved_state(record)
    return amendment,record


class CompletionCollector(original.Collector):
    def __init__(self,client,records,prompt,identity,amendment,amendment_record):
        super().__init__(client,records,prompt,identity)
        self.amendment=amendment;self.amendment_record=amendment_record
        self.additional_client=client.with_options(timeout=amendment['additional_request_timeout_seconds'],max_retries=0)

    def one(self,record):
        case=record['transport_id'];path=original.WORK/'items'/f'{case}.json';parent_hash=original.jhash(self.identity)
        if path.exists():
            # Original implementation already validates identity, status and
            # probability; this path never makes an API call.
            return super().one(record)
        tokens,responses,start=history(self.budget,case,parent_hash)
        if responses:
            check(responses[-1]['status']!='completed','prior_complete_unsaved_response_requires_review')
        check(start<3,'amended_completion_limit_exhausted')
        counted=self.count(record)
        for generation in range(start,3):
            if generation==2:
                check(len(responses)==2 and all(r['status']=='incomplete' and
                      r.get('incomplete_details',{}).get('reason')=='max_output_tokens' for r in responses),
                      'third_tier_requires_both_original_exhaustions')
            cap=CAPS[generation];response=None
            for transport in range(2):
                if self.stop.is_set():raise original.StopCollection('collection_stopped')
                token=self.budget.reserve(counted,cap,case,f'{generation}:{transport}')
                try:
                    client=self.additional_client if generation==2 else self.client
                    response=client.responses.create(**original.request_payload(record,self.prompt,cap)).model_dump(mode='json')
                except Exception as exc:
                    status=getattr(exc,'status_code',None);code=getattr(exc,'code',None)
                    self.budget.unknown(token,'transport_or_http_failure')
                    original.save(original.WORK/'errors'/f'{token}.json',{'status_code':status,'exception_type':type(exc).__name__,
                        'error_code':code if isinstance(code,str) and len(code)<100 else None,'occurred_utc':original.now()})
                    if status in (400,401,403,404) or code in PERMANENT_CODES or transport==1:
                        raise original.StopCollection('api_access_billing_or_transport_failure') from None
                    time.sleep(2);continue
                self.budget.settle(token,response)
                attempt={'response':response,'case_id':case,'completion_attempt':generation,'transport_attempt':transport,
                         'output_cap':cap,'identity_sha256':parent_hash,
                         'completion_amendment_identity_sha256':self.amendment_record['identity_sha256']}
                original.save(original.WORK/'attempts'/f'{token}.json',attempt)
                tokens.append(token);responses.append(response);break
            check(response is not None,'no_response')
            if response.get('status')=='incomplete' and response.get('incomplete_details',{}).get('reason')=='max_output_tokens':
                if generation<2:continue
                raise original.StopCollection('amended_completion_limit_exhausted')
            value=original.parse_probability(response)
            item={'status':'complete','probability_correct':value,'response':response,'attempts':tokens,
                  'completion_retry':generation,'identity_sha256':parent_hash,'completed_utc':original.now(),
                  'completion_amendment_identity_sha256':self.amendment_record['identity_sha256']}
            original.save(path,item);return item
        raise original.StopCollection('amended_completion_limit_exhausted')

    def finalize(self):
        validate_preserved_state(self.amendment_record)
        items=[read(original.WORK/'items'/f"{r['transport_id']}.json") for r in self.records]
        probabilities=np.asarray([original.parse_probability(s['response']) for s in items],dtype=np.float64)
        models=sorted({s['response']['model'] for s in items})
        check(len(models)==1 and models[0].startswith(original.MODEL),'resolved_model_changed_within_collection')
        scores=original.WORK/'verifier_scores.npz'
        with scores.open('wb') as output:np.savez_compressed(output,transport_ids=np.asarray([r['transport_id'] for r in self.records]),probabilities=probabilities)
        scores.chmod(0o600)
        usage=self.budget.summary();completed_retry_cases=sum(s['completion_retry']>0 for s in items)
        retry_generations=sum(s['completion_retry'] for s in items);third_tier=sum(s['completion_retry']==2 for s in items)
        a=self.amendment_record
        metadata={'amendment_sha256':a['identity']['amendment_sha256'],'identity_sha256':a['identity_sha256'],
            'identity_file_sha256':original.sha(original.WORK/'completion_amendment_identity.json'),
            'source_sha256':a['identity']['source_sha256'],'parent_identity_sha256':original.jhash(self.identity),
            'additional_max_output_tokens':32768,'research_cases_complete_at_amendment':self.amendment['research_cases_complete_at_amendment'],
            'scientific_analysis_protocol_changed':False,'amended_case_count':third_tier,
            'preserved_pre_amendment_items':len(read(original.WORK/'pre_completion_amendment_snapshot.json')['items_sha256']),
            'pre_amendment_item_hashes_preserved':True}
        manifest={'status':'complete','n':len(self.records),'incomplete_count':0,'scores_sha256':original.sha(scores),
            'mapping_sha256':self.identity['mapping_sha256'],'input_sha256':self.identity['input_sha256'],
            'model_config':self.identity['model_config'],'resolved_models':models,'identity_sha256':original.jhash(self.identity),
            'completed_utc':original.now(),'usage':usage,'failures':usage['failed_generation_attempts'],
            'retries':usage['retry_generation_attempts'],'completion_amendment':metadata,
            'failures_and_retries':{'unresolved_final_case_failures':0,'completion_retry_cases':completed_retry_cases,
                'completion_retry_generation_attempts':retry_generations,'additional_32768_completion_cases':third_tier,
                'unknown_usage_requests':usage['unknown_usage_requests'],
                'scope':'Aggregate failures/retries include technical synthetic requests. completion_retry_cases counts real cases needing any completion retry; completion_retry_generation_attempts counts additional real completion generations, excluding transport retries. additional_32768_completion_cases counts real third-tier completions.'},
            'items_sha256':{r['transport_id']:original.sha(original.WORK/'items'/f"{r['transport_id']}.json") for r in self.records}}
        original.save(original.WORK/'manifest.json',manifest);return manifest


def run(args):
    records,prompt,identity=original.prepare()
    amendment,record=prepare_amendment(records,identity)
    if args.stage=='prepare':
        print(json.dumps({'status':'amendment_prepared','n':len(records),'amendment_identity_sha256':record['identity_sha256']}));return
    check(args.key_file is not None,'key_file_required')
    import openai
    client=openai.OpenAI(api_key=original.read_key(args.key_file),base_url='https://api.openai.com/v1',max_retries=0,timeout=240.)
    try:
        collector=CompletionCollector(client,records,prompt,identity,amendment,record)
        # The original technical pilot and synthetic scores are preserved;
        # successful cases are cached, and no pilot receipt is overwritten.
        collector.batch(records,'full_collection_completion_v2')
        manifest=collector.finalize()
        print(json.dumps({'status':'complete','n':manifest['n'],'usage':manifest['usage'],
                          'amended_case_count':manifest['completion_amendment']['amended_case_count']}),flush=True)
    finally:client.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--key-file',type=Path)
    parser.add_argument('--stage',choices=['prepare','collect'],default='prepare');args=parser.parse_args()
    try:
        with original.WorkspaceLock(original.WORK/'collection.lock'):run(args)
    except original.StopCollection as exc:
        if str(exc)!='collection_workspace_already_locked':
            original.save(original.WORK/'completion_amendment_stop_status.json',{'status':'stopped','reason':str(exc),'utc':original.now()})
        print(json.dumps({'status':'stopped','reason':str(exc)}),flush=True);raise SystemExit(2) from None
    except Exception as exc:
        original.save(original.WORK/'completion_amendment_stop_status.json',{'status':'stopped','reason':'unexpected_local_error',
            'exception_type':type(exc).__name__,'utc':original.now()})
        print(json.dumps({'status':'stopped','reason':'unexpected_local_error','exception_type':type(exc).__name__}),flush=True)
        raise SystemExit(2) from None


if __name__=='__main__':main()
