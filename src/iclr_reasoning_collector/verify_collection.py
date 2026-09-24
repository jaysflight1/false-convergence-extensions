"""Read-only, independent post-collection integrity and conservative-cost audit.

No collector import, API client, credentials, network access, outcome labels or
scientific comparisons. Reports contain aggregate counts and hashes only.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / 'experiments/iclr_2027_reasoning_verifier'
COLLECTION = ROOT / 'local_analysis/iclr_2027_reasoning_20260924/collection'
SEMANTIC = ROOT / 'local_analysis/iclr_2027_semantic_20260923'
INPUT_RATE = 2500
OUTPUT_RATE = 10000
CAP = 95_000_000_000
SCHEMA = {'type':'object','properties':{'probability_correct':{'type':'number','minimum':0,'maximum':1}},
          'required':['probability_correct'],'additionalProperties':False}
SYNTHETICS = [dict(transport_id='synthetic_correct',question='What is 2 + 2?',terminal_response='4'),
              dict(transport_id='synthetic_incorrect',question='What is 2 + 2?',terminal_response='5')]
PERMANENT_CODES = {'insufficient_quota','credit_balance_exhausted','organization_spend_limit_exceeded',
                   'project_spend_limit_exceeded','organization_usage_limit_exceeded'}
COST_BASIS = ('Conservative upper estimate: all input tokens priced at cache-write rate, output at standard rate; '
              'unknown requests retain full maximum reservation. Not a provider invoice.')


class AuditError(RuntimeError):
    """Fixed content-free failure code; never include private values."""


def require(value, code):
    if not value:
        raise AuditError(code)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    data=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def unique_object(pairs):
    out={}
    for key,value in pairs:
        require(key not in out,'duplicate_json_key')
        out[key]=value
    return out


def json_text(text):
    try:
        return json.loads(text,object_pairs_hook=unique_object,
                          parse_constant=lambda _: (_ for _ in ()).throw(AuditError('nonfinite_json_value')))
    except AuditError:
        raise
    except (ValueError,TypeError):
        raise AuditError('invalid_json') from None


def read_json(path):
    return json_text(Path(path).read_text())


def timestamp(value):
    try:
        result=datetime.fromisoformat(value.replace('Z','+00:00'))
    except (ValueError,TypeError,AttributeError):
        raise AuditError('invalid_timestamp') from None
    require(result.tzinfo is not None,'timezone_missing')
    return result


@contextmanager
def finished_workspace(path):
    """Take a shared read lock without creating or changing the lock file."""
    require((path/'manifest.json').is_file(),'collection_manifest_not_ready')
    require((path/'collection.lock').is_file(),'collection_lock_missing')
    with (path/'collection.lock').open('r') as handle:
        try:
            fcntl.flock(handle.fileno(),fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:
            raise AuditError('collection_still_running') from None
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def count_payload_hash(record,prompt,model):
    payload={'model':model,'instructions':prompt,
             'input':[{'role':'user','content':json.dumps({'question':record['question'],
                'candidate_response':record['terminal_response']},ensure_ascii=False)}],
             'reasoning':{'effort':'medium'},'tools':[],'truncation':'disabled',
             'text':{'format':{'type':'json_schema','name':'answer_correctness','strict':True,'schema':SCHEMA}}}
    return canonical_hash(payload)


def probability(response):
    require(isinstance(response,dict) and response.get('status')=='completed','noncompleted_final_response')
    chunks=[]
    require(isinstance(response.get('output'),list),'missing_response_output')
    for block in response['output']:
        require(block.get('type') in ('reasoning','message'),'unexpected_response_output_type')
        if block.get('type')=='message':
            require(isinstance(block.get('content'),list),'missing_message_content')
            for part in block['content']:
                require(part.get('type')=='output_text' and isinstance(part.get('text'),str),'refusal_or_invalid_content')
                chunks.append(part['text'])
    value=json_text(''.join(chunks))
    require(isinstance(value,dict) and set(value)=={'probability_correct'},'probability_schema_mismatch')
    result=value['probability_correct']
    require(type(result) in (int,float) and math.isfinite(result) and 0<=result<=1,'invalid_probability')
    return float(result)


def predicted_pilot(records):
    ordered=sorted(records,key=lambda r:(-len(r['question'].encode())-len(r['terminal_response'].encode()),r['transport_id']))
    first=ordered[:8];chosen={r['transport_id'] for r in first}
    rest=sorted((r for r in records if r['transport_id'] not in chosen),
                key=lambda r:hashlib.sha256(('pilot-v1:'+r['transport_id']).encode()).hexdigest())
    return [r['transport_id'] for r in first+rest[:20]]


def recompute_usage(requests):
    rows=list(requests.values())
    return {'request_attempts':len(rows),
            'usage_cost_upper_usd':sum(r['charged_upper_nanodollars'] for r in rows)/1e9,
            'unknown_usage_requests':sum(r['status']=='unknown_usage' for r in rows),
            'failed_generation_attempts':sum(r['status']=='unknown_usage' or r.get('response_status')!='completed' for r in rows),
            'retry_generation_attempts':len(rows)-len({r['case_id'] for r in rows}),
            'input_tokens':sum(r.get('usage',{}).get('input_tokens',0) for r in rows),
            'output_tokens':sum(r.get('usage',{}).get('output_tokens',0) for r in rows),
            'reasoning_tokens':sum(r.get('usage',{}).get('output_tokens_details',{}).get('reasoning_tokens',0) for r in rows),
            'cost_basis':COST_BASIS}


def check_budget_events(events,expected_final,cap):
    current=peak=0
    for _,_,delta in sorted(events):
        current+=delta;peak=max(peak,current)
        require(0<=current<=cap,'historical_budget_cap_exceeded')
    require(current==expected_final,'budget_event_sum_mismatch')
    return peak


def amendment_evidence(collection,manifest,parent,protocol_path,prompt_path,source_path,
                       all_ids,real_ids,amendment_path,amendment_source_path):
    """Validate v2's immutable pre-state and source bindings without model calls.

    A v1 manifest remains valid only when no v2 identity exists. The public
    amendment can exist independently while a collection is still genuinely v1.
    """
    identity_path=collection/'completion_amendment_identity.json'
    if 'completion_amendment' not in manifest:
        require(not identity_path.exists(),'undeclared_completion_amendment')
        return None
    amendment=read_json(amendment_path);record=read_json(identity_path);identity=record['identity']
    metadata=manifest['completion_amendment']
    require(amendment['amendment']=='iclr_reasoning_verifier_completion_v2' and
            amendment['scientific_analysis_protocol_changed'] is False and
            amendment['additional_completion_attempts']==1 and amendment['additional_max_output_tokens']==32768 and
            amendment['completion_attempts_per_case']==3 and amendment['transport_attempts_per_generation']==2 and
            amendment['additional_request_timeout_seconds']==900 and amendment['total_usage_cap_usd']==95,
            'completion_amendment_configuration_mismatch')
    require(amendment['parent_identity_sha256']==parent['identity_sha256'] and
            amendment['original_protocol_sha256']==digest(protocol_path) and
            amendment['original_prompt_sha256']==digest(prompt_path) and
            amendment['original_collector_source_sha256']==digest(source_path),'completion_amendment_parent_mismatch')
    require(record['identity_sha256']==canonical_hash(identity)==metadata['identity_sha256'] and
            metadata['identity_file_sha256']==digest(identity_path),'completion_amendment_identity_mismatch')
    require(identity['parent_identity_sha256']==parent['identity_sha256']==metadata['parent_identity_sha256'] and
            identity['parent_identity_file_sha256']==digest(collection/'identity.json'),
            'completion_amendment_parent_identity_changed')
    require(identity['amendment_sha256']==metadata['amendment_sha256']==digest(amendment_path) and
            identity['source_sha256']==metadata['source_sha256']==digest(amendment_source_path),
            'completion_amendment_source_or_policy_changed')
    snapshot_path=collection/'pre_completion_amendment_snapshot.json'
    ledger_path=collection/'pre_completion_amendment_budget_ledger.json'
    pilot_path=collection/'pre_completion_amendment_pilot.json'
    require(identity['snapshot_sha256']==digest(snapshot_path) and
            identity['pre_amendment_ledger_sha256']==digest(ledger_path) and
            identity['pre_amendment_pilot_sha256']==digest(pilot_path)==digest(collection/'pilot.json'),
            'pre_amendment_archived_evidence_changed')
    snapshot=read_json(snapshot_path);before=read_json(ledger_path)
    require(snapshot['parent_identity_sha256']==parent['identity_sha256'] and
            snapshot['amendment_sha256']==digest(amendment_path) and snapshot['ledger_sha256']==digest(ledger_path),
            'pre_amendment_snapshot_binding_mismatch')
    created=timestamp(snapshot['created_utc']);frozen=timestamp(record['frozen_utc'])
    require(timestamp(parent['frozen_utc'])<=timestamp(amendment['recorded_utc'])<=created<=frozen<=timestamp(manifest['completed_utc']),
            'completion_amendment_freeze_order_mismatch')
    # The archived snapshot binds filenames (including .json), unlike the
    # final manifest, which binds bare transport IDs. Never infer path access
    # from an unchecked snapshot key.
    require(all(isinstance(k,str) and re.fullmatch('[A-Za-z0-9_-]{1,100}\\.json',k)
                for k in snapshot['items_sha256']),'invalid_pre_amendment_snapshot_filename')
    saved={Path(k).stem for k in snapshot['items_sha256']};synthetics={r['transport_id'] for r in SYNTHETICS}
    require(saved<=all_ids and saved-set(real_ids)==synthetics and
            len(saved&set(real_ids))==amendment['research_cases_complete_at_amendment'] and
            len(synthetics)==amendment['technical_synthetic_cases_complete_at_amendment'],
            'pre_amendment_completed_counts_mismatch')
    require(all(digest(collection/'items'/filename)==value for filename,value in snapshot['items_sha256'].items()),
            'pre_amendment_completed_item_changed')
    require(before['cap_nanodollars']==CAP and isinstance(before['requests'],dict) and
            all(r['status'] in ('metered','unknown_usage') for r in before['requests'].values()),
            'pre_amendment_unsettled_or_invalid_ledger')
    current=read_json(collection/'budget_ledger.json')['requests']
    require(all(k in current and current[k]==r for k,r in before['requests'].items()),'original_request_ledger_changed')
    require(all(timestamp(r['settled_utc'])<=created for r in before['requests'].values()),'pre_amendment_request_after_snapshot')
    require(sum(r['charged_upper_nanodollars'] for r in before['requests'].values())/1e9==
            amendment['conservative_usage_upper_usd_at_amendment'],'pre_amendment_cost_mismatch')
    prior_cases={r['case_id'] for r in before['requests'].values()}
    require(saved<=prior_cases<=all_ids and len(prior_cases-saved)==amendment['double_exhausted_cases_at_amendment'],
            'pre_amendment_unfinished_case_count_mismatch')
    require(metadata['additional_max_output_tokens']==32768 and metadata['scientific_analysis_protocol_changed'] is False and
            metadata['research_cases_complete_at_amendment']==amendment['research_cases_complete_at_amendment'] and
            metadata['preserved_pre_amendment_items']==len(saved) and metadata['pre_amendment_item_hashes_preserved'] is True,
            'completion_amendment_manifest_mismatch')
    return {'amendment':amendment,'identity_sha256':record['identity_sha256'],'frozen_utc':frozen,
            'snapshot_utc':created,'saved':saved,'prior_requests':before['requests'],'unfinished':prior_cases-saved,
            'verified_sha256':{'completion_amendment':digest(amendment_path),'completion_amendment_identity':digest(identity_path),
                'completion_amendment_source':digest(amendment_source_path),'pre_amendment_snapshot':digest(snapshot_path),
                'pre_amendment_ledger':digest(ledger_path),'pre_amendment_pilot':digest(pilot_path)}}


def audit_collection(collection, export_path, mapping_path, export_manifest_path, original_verification_path,
                     protocol_path, prompt_path, source_path, *, expected_n=1436,
                     amendment_path=None,amendment_source_path=None):
    collection=Path(collection)
    with finished_workspace(collection):
        return _audit(collection,Path(export_path),Path(mapping_path),Path(export_manifest_path),
                      Path(original_verification_path),Path(protocol_path),Path(prompt_path),Path(source_path),expected_n,
                      Path(amendment_path) if amendment_path else PUBLIC/'COMPLETION_AMENDMENT_V2.json',
                      Path(amendment_source_path) if amendment_source_path else ROOT/'src/iclr_reasoning_collector/resume_v2.py')


def _audit(collection,export_path,mapping_path,export_manifest_path,original_verification_path,
           protocol_path,prompt_path,source_path,expected_n,amendment_path,amendment_source_path):
    manifest=read_json(collection/'manifest.json');record=read_json(collection/'identity.json');identity=record['identity']
    protocol=read_json(protocol_path);prompt=prompt_path.read_text();model=protocol['model']
    require(model=='gpt-6-sol' and protocol['response_schema']==SCHEMA and
            protocol['budget']['total_usage_cap_usd']==95 and
            protocol['budget']['cache_write_usd_per_million']==2.5 and protocol['budget']['output_usd_per_million']==10,
            'frozen_model_or_cost_protocol_mismatch')
    require(protocol['max_output_tokens']==4096 and protocol['incomplete_retry_max_output_tokens']==8192 and
            protocol['completion_attempts_per_case']==2 and protocol['transport_attempts_per_generation']==2 and
            protocol['reasoning']=={'effort':'medium'} and protocol['store'] is False and protocol['tools']==[] and
            protocol['truncation']=='disabled' and protocol['service_tier']=='default','frozen_collection_protocol_mismatch')
    require(manifest['status']=='complete' and manifest['n']==expected_n and manifest['incomplete_count']==0,
            'incomplete_cohort_manifest')
    require(record['identity_sha256']==canonical_hash(identity)==manifest['identity_sha256'],'identity_hash_mismatch')
    require(identity['protocol_sha256']==digest(protocol_path) and identity['prompt_sha256']==digest(prompt_path) and
            identity['source_sha256']==digest(source_path),'frozen_source_or_prompt_changed')
    expected_config={'model':model,'reasoning':{'effort':'medium'},'max_output_tokens':4096,'retry_max_output_tokens':8192,
                     'prompt_sha256':digest(prompt_path),'store':False,'service_tier':'default','tools':[],'truncation':'disabled'}
    require(identity['model_config']==expected_config==manifest['model_config'],'model_config_mismatch')
    original=read_json(original_verification_path);export_manifest=read_json(export_manifest_path);mapping=read_json(mapping_path)
    require(original['status']=='passed' and original['verified_file_sha256']['mapping']==digest(mapping_path) and
            original['verified_file_sha256']['export_manifest']==digest(export_manifest_path),'original_provenance_changed')
    require(digest(export_path)==export_manifest['inputs_sha256']==identity['input_sha256']==manifest['input_sha256'] and
            digest(mapping_path)==export_manifest['mapping_sha256']==identity['mapping_sha256']==manifest['mapping_sha256'],
            'input_or_mapping_hash_mismatch')
    with export_path.open() as handle:
        records=[json_text(line) for line in handle]
    ids=[r['transport_id'] for r in records]
    require(len(ids)==expected_n and len(set(ids))==expected_n and ids==[r['transport_id'] for r in mapping['rows']],
            'original_cohort_order_or_uniqueness_mismatch')
    require(canonical_hash(ids)==identity['transport_order_sha256'],'original_order_hash_mismatch')
    require(not set(ids)&{r['transport_id'] for r in SYNTHETICS},'synthetic_cohort_id_collision')
    for row,m in zip(records,mapping['rows'],strict=True):
        require(set(row)=={'transport_id','question','terminal_response'},'input_allowlist_violation')
        require(all(isinstance(v,str) and v for v in row.values()) and re.fullmatch('[A-Za-z0-9_-]{1,100}',row['transport_id']),
                'invalid_input_fields')
        require(hashlib.sha256(row['question'].encode()).hexdigest()==m['question_sha256'] and
                hashlib.sha256(row['terminal_response'].encode()).hexdigest()==m['terminal_response_sha256'],'input_item_hash_mismatch')
    all_records={r['transport_id']:r for r in records+SYNTHETICS};all_ids=set(all_records)
    amendment=amendment_evidence(collection,manifest,record,protocol_path,prompt_path,source_path,
                                all_ids,ids,amendment_path,amendment_source_path)
    allowed_caps=(4096,8192,32768) if amendment else (4096,8192)
    require(set(manifest['items_sha256'])==set(ids),'manifest_missing_or_extra_cohort_item')
    for sub in ('items','counts'):
        require({p.stem for p in (collection/sub).glob('*.json')}==all_ids,'missing_or_orphan_case_file')
    counts={};items={}
    for case,row in all_records.items():
        counts[case]=read_json(collection/'counts'/f'{case}.json')
        count=counts[case]
        require(type(count['input_tokens']) is int and 0<count['input_tokens']<=272000 and
                count['payload_sha256']==count_payload_hash(row,prompt,model),'count_payload_or_tokens_mismatch')
        item=read_json(collection/'items'/f'{case}.json');items[case]=item
        require(item['identity_sha256']==record['identity_sha256'] and item['status']=='complete','item_identity_mismatch')
        value=probability(item['response'])
        require(type(item['probability_correct']) in (int,float) and item['probability_correct']==value,'saved_probability_mismatch')
        require(type(item['completion_retry']) is int and item['completion_retry'] in range(len(allowed_caps)),
                'invalid_completion_retry_count')
        if amendment:
            if case in amendment['saved']:
                require('completion_amendment_identity_sha256' not in item,'pre_amendment_item_has_amended_lineage')
            else:
                require(item.get('completion_amendment_identity_sha256')==amendment['identity_sha256'],
                        'amended_item_lineage_mismatch')
                require(amendment['frozen_utc']<=timestamp(item['completed_utc']),'amended_item_before_freeze')
        else:
            require('completion_amendment_identity_sha256' not in item,'undeclared_amended_item')
        if case in manifest['items_sha256']:
            require(digest(collection/'items'/f'{case}.json')==manifest['items_sha256'][case],'item_file_hash_mismatch')
    scores_path=collection/'verifier_scores.npz'
    require(digest(scores_path)==manifest['scores_sha256'],'score_archive_hash_mismatch')
    with np.load(scores_path,allow_pickle=False) as data:
        require(set(data.files)=={'transport_ids','probabilities'},'unexpected_score_archive_fields')
        require(data['transport_ids'].tolist()==ids and data['probabilities'].shape==(expected_n,) and
                data['probabilities'].dtype==np.dtype('float64'),'score_order_shape_or_dtype_mismatch')
        require(np.array_equal(data['probabilities'],np.asarray([probability(items[k]['response']) for k in ids],dtype=float)),
                'score_archive_disagrees_with_responses')
    ledger_path=collection/'budget_ledger.json';ledger=read_json(ledger_path);requests=ledger['requests']
    require(ledger['cap_nanodollars']==CAP and isinstance(requests,dict),'invalid_budget_ledger')
    require({r['case_id'] for r in requests.values()}==all_ids,'missing_or_orphan_ledger_case')
    meter_tokens={k for k,r in requests.items() if r['status']=='metered'}
    unknown_tokens={k for k,r in requests.items() if r['status']=='unknown_usage'}
    require(len(meter_tokens|unknown_tokens)==len(requests),'unsettled_or_invalid_budget_request')
    require({p.stem for p in (collection/'attempts').glob('*.json')}==meter_tokens,'missing_or_orphan_attempt_file')
    require({p.stem for p in (collection/'errors').glob('*.json')}==unknown_tokens,'missing_or_orphan_error_file')
    attempts={};case_requests={k:{} for k in all_ids};response_ids=set();resolved_models=set();events=[]
    ended=timestamp(manifest['completed_utc']);frozen=timestamp(record['frozen_utc'])
    for token,r in requests.items():
        require(re.fullmatch('[0-9a-f]{32}',token) is not None,'invalid_request_token')
        require(re.fullmatch('[012]:[01]' if amendment else '[01]:[01]',r['attempt']) is not None,'invalid_attempt_index')
        generation,transport=map(int,r['attempt'].split(':'));case=r['case_id']
        require((generation,transport) not in case_requests[case],'duplicate_case_attempt_index')
        case_requests[case][generation,transport]=token
        output_cap=allowed_caps[generation]
        count=counts[case]['input_tokens'];maximum=(count+1024)*INPUT_RATE+output_cap*OUTPUT_RATE
        require(r['counted_input_tokens']==count and r['output_token_cap']==output_cap and
                r['reserved_nanodollars']==maximum,'reservation_amount_or_token_cap_mismatch')
        reserved=timestamp(r['reserved_utc']);settled=timestamp(r['settled_utc'])
        require(frozen<=reserved<=settled<=ended,'request_event_order_mismatch')
        prior=amendment and token in amendment['prior_requests']
        if amendment and not prior:
            require(amendment['frozen_utc']<=reserved,'amended_request_before_freeze')
            require(case not in amendment['saved'],'completed_pre_amendment_case_regenerated')
        if prior:
            require(generation<2,'third_tier_precedes_amendment')
        require(timestamp(counts[case]['counted_utc'])<=reserved,'token_count_after_dispatch')
        if r['status']=='metered':
            attempt=read_json(collection/'attempts'/f'{token}.json');attempts[token]=attempt
            require(attempt['case_id']==case and attempt['completion_attempt']==generation and
                    attempt['transport_attempt']==transport and attempt['output_cap']==output_cap and
                    attempt['identity_sha256']==record['identity_sha256'],'attempt_lineage_mismatch')
            if amendment and not prior:
                require(attempt.get('completion_amendment_identity_sha256')==amendment['identity_sha256'],
                        'amended_attempt_lineage_mismatch')
            else:
                require('completion_amendment_identity_sha256' not in attempt,'original_attempt_has_amended_lineage')
            response=attempt['response'];usage=response['usage']
            require(usage==r['usage'] and response['id']==r['response_id'] and response['status']==r['response_status'],
                    'attempt_ledger_response_mismatch')
            require(isinstance(response['id'],str) and response['id'] and response['id'] not in response_ids,'missing_or_duplicate_response_id')
            response_ids.add(response['id']);resolved_models.add(response['model'])
            require(isinstance(response['model'],str) and response['model'].startswith(model),'unexpected_resolved_model')
            fmt=response.get('text',{}).get('format',{})
            echoed_schema=fmt.get('schema_',fmt.get('schema'))
            require(not ('schema' in fmt and 'schema_' in fmt),'duplicate_echoed_schema_alias')
            require(response.get('instructions')==prompt and response.get('max_output_tokens')==output_cap and
                    response.get('store') is False and response.get('service_tier')=='default' and
                    response.get('tools')==[] and response.get('truncation')=='disabled' and
                    response.get('reasoning',{}).get('effort')=='medium' and fmt.get('type')=='json_schema' and
                    fmt.get('name')=='answer_correctness' and fmt.get('strict') is True and echoed_schema==SCHEMA,
                    'response_echoed_configuration_mismatch')
            ni,no=usage['input_tokens'],usage['output_tokens']
            require(type(ni) is int and type(no) is int and 0<=ni<=count+1024 and 0<=no<=output_cap,'metered_usage_exceeds_request_bound')
            reasoning=usage.get('output_tokens_details',{}).get('reasoning_tokens',0)
            require(type(reasoning) is int and 0<=reasoning<=no,'invalid_reasoning_usage')
            if 'total_tokens' in usage:
                require(usage['total_tokens']==ni+no,'total_token_usage_mismatch')
            charged=ni*INPUT_RATE+no*OUTPUT_RATE
            require(r['charged_upper_nanodollars']==charged<=maximum,'metered_charge_mismatch')
        else:
            require(r['reason']=='transport_or_http_failure' and r['charged_upper_nanodollars']==maximum,'unknown_usage_reservation_released')
            error=read_json(collection/'errors'/f'{token}.json')
            require(error.get('status_code') not in (400,401,403,404) and error.get('error_code') not in PERMANENT_CODES,
                    'permanent_failure_improperly_retried')
        events.extend([(reserved,0,maximum),(settled,1,r['charged_upper_nanodollars']-maximum)])
    require(len(resolved_models)==1 and manifest['resolved_models']==sorted(resolved_models),'resolved_model_changed')
    for case,indexed in case_requests.items():
        successful=[];expected_indices=set();last_generation=items[case]['completion_retry']
        previous_time=None
        for generation in range(last_generation+1):
            first=(generation,0);require(first in indexed,'missing_first_transport_attempt')
            expected_indices.add(first);token=indexed[first];r=requests[token]
            if previous_time is not None:
                require(previous_time<=timestamp(r['reserved_utc']),'retry_before_previous_attempt_settled')
            if r['status']=='unknown_usage':
                second=(generation,1);require(second in indexed,'missing_transport_retry')
                expected_indices.add(second);token=indexed[second];later=requests[token]
                require(later['status']=='metered' and timestamp(r['settled_utc'])<=timestamp(later['reserved_utc']),
                        'invalid_transport_retry_lineage')
                r=later
            require(r['status']=='metered','missing_successful_generation_attempt')
            response=attempts[token]['response'];successful.append(token);previous_time=timestamp(r['settled_utc'])
            if generation<last_generation:
                require(generation<len(allowed_caps)-1 and response['status']=='incomplete' and
                        response.get('incomplete_details',{}).get('reason')=='max_output_tokens','unpermitted_completion_retry')
            else:
                probability(response)
                require(canonical_hash(response)==canonical_hash(items[case]['response']),'final_item_not_last_permitted_response')
        require(set(indexed)==expected_indices and items[case]['attempts']==successful,'extra_attempt_or_item_lineage_mismatch')
        require(previous_time<=timestamp(items[case]['completed_utc'])<=ended,'item_completion_time_mismatch')
        if amendment and case in amendment['unfinished']:
            # Original stopped case must already have both eligible failed
            # generations in the frozen ledger, never merely one failure.
            original_indices={key:token for key,token in indexed.items() if token in amendment['prior_requests']}
            prior_metered=[(key,token) for key,token in original_indices.items() if requests[token]['status']=='metered']
            require(len(prior_metered)==2 and {key[0] for key,_ in prior_metered}=={0,1} and
                    all(attempts[token]['response']['status']=='incomplete' and
                        attempts[token]['response'].get('incomplete_details',{}).get('reason')=='max_output_tokens'
                        for _,token in prior_metered),'pre_amendment_case_not_double_exhausted')
            require(last_generation==2,'pre_amendment_exhausted_case_not_completed_at_third_tier')
    peak=check_budget_events(events,sum(r['charged_upper_nanodollars'] for r in requests.values()),CAP)
    usage=recompute_usage(requests)
    require(manifest['usage']==usage and usage['usage_cost_upper_usd']<=95,'final_usage_summary_mismatch')
    require(manifest['failures']==usage['failed_generation_attempts'] and manifest['retries']==usage['retry_generation_attempts'],
            'failure_or_retry_total_mismatch')
    retry_summary=manifest['failures_and_retries']
    completion_retry_cases=sum(items[k]['completion_retry']>0 for k in ids)
    completion_retries=sum(items[k]['completion_retry'] for k in ids)
    third_tier_cases=sum(items[k]['completion_retry']==2 for k in ids)
    require(retry_summary['unresolved_final_case_failures']==0 and retry_summary['completion_retry_cases']==completion_retry_cases and
            retry_summary['unknown_usage_requests']==usage['unknown_usage_requests'],'failure_retry_breakdown_mismatch')
    if amendment:
        require(retry_summary['completion_retry_generation_attempts']==completion_retries and
                retry_summary['additional_32768_completion_cases']==third_tier_cases==manifest['completion_amendment']['amended_case_count'],
                'amended_retry_case_or_generation_count_mismatch')
    pilot=read_json(collection/'pilot.json');pilot_ids=predicted_pilot(records);pilot_end=timestamp(pilot['completed_utc'])
    require(pilot['status']=='passed' and pilot['n']==28 and len(pilot_ids)==28 and pilot['pilot_ids']==pilot_ids and
            pilot['all_final_outputs_valid'] is True and pilot['no_labels_or_probe_scores_accessed'] is True,'pilot_selection_or_status_mismatch')
    pilot_retries=sum(items[k]['completion_retry'] for k in pilot_ids)
    require(pilot_retries<=2 and pilot['first_attempt_incomplete_count']==pilot_retries,'pilot_retry_gate_mismatch')
    pilot_cases=set(pilot_ids)|{r['transport_id'] for r in SYNTHETICS}
    if amendment:
        require(pilot_cases<=amendment['saved'],'amendment_predates_completed_pilot')
    pilot_requests={k:r for k,r in requests.items() if r['case_id'] in pilot_cases}
    require(pilot['usage']==recompute_usage(pilot_requests),'pilot_usage_summary_mismatch')
    require(all(timestamp(r['settled_utc'])<=pilot_end for r in pilot_requests.values()) and
            all(pilot_end<=timestamp(r['reserved_utc']) for r in requests.values() if r['case_id'] not in pilot_cases),
            'full_collection_started_before_pilot_gate')
    report={'status':'passed','verified_utc':datetime.now(timezone.utc).isoformat(),'n':expected_n,
            'unique_original_ids':expected_n,'synthetic_case_count':len(SYNTHETICS),'all_scores_exactly_match_raw_responses':True,
            'all_case_and_attempt_lineages_verified':True,'metered_attempts':len(meter_tokens),
            'unknown_usage_attempts':len(unknown_tokens),'completion_retry_cases':completion_retry_cases,
            'completion_retry_generation_attempts':completion_retries,'additional_32768_completion_cases':third_tier_cases,
            'peak_reserved_cost_upper_usd':peak/1e9,'usage':usage,'pilot_cases':28,'pilot_completion_retries':pilot_retries,
            'no_missing_or_orphan_cases':True,'read_only_collection_audit':True,
            'scope':'Integrity and conservative usage accounting only; no outcome labels or scientific metrics. Usage upper estimate is not a provider invoice.',
            'verified_sha256':{'manifest':digest(collection/'manifest.json'),'identity':digest(collection/'identity.json'),
                'ledger':digest(ledger_path),'scores':digest(scores_path),'pilot':digest(collection/'pilot.json'),
                'protocol':digest(protocol_path),'prompt':digest(prompt_path),'collector_source':digest(source_path),
                'original_mapping':digest(mapping_path),'original_input':digest(export_path),
                'items_hash_map':canonical_hash({k:digest(collection/'items'/f'{k}.json') for k in all_ids}),
                'attempts_hash_map':canonical_hash({k:digest(collection/'attempts'/f'{k}.json') for k in meter_tokens}),
                'audit_source':digest(__file__)}}
    if amendment:
        report.update(completion_amendment_validated=True,pre_amendment_items_preserved=len(amendment['saved']),
                      pre_amendment_research_items_preserved=len(amendment['saved']&set(ids)),
                      pre_amendment_request_history_preserved=True,third_tier_requires_both_original_token_limit_failures=True)
        report['verified_sha256'].update(amendment['verified_sha256'])
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PUBLIC/'COLLECTION_INTEGRITY_AUDIT.json')
    args=parser.parse_args()
    try:
        require(args.output.resolve().parent==PUBLIC.resolve(),'audit_output_outside_public_report_directory')
        require(not args.output.exists(),'audit_output_already_exists')
        report=audit_collection(COLLECTION,SEMANTIC/'export/remote/inputs.jsonl',SEMANTIC/'export/private/mapping.json',
             SEMANTIC/'export/private/manifest.json',SEMANTIC/'private/independent_verification.json',
             PUBLIC/'FROZEN_PROTOCOL.json',PUBLIC/'PROMPT.txt',ROOT/'src/iclr_reasoning_collector/collect.py')
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({'status':'passed','n':report['n'],'usage_cost_upper_usd':report['usage']['usage_cost_upper_usd'],
                          'unknown_usage_attempts':report['unknown_usage_attempts']}))
    except AuditError as exc:
        print(json.dumps({'status':'failed','reason':str(exc)}));raise SystemExit(2) from None
    except Exception as exc:
        print(json.dumps({'status':'failed','reason':'unexpected_local_audit_error','exception_type':type(exc).__name__}))
        raise SystemExit(2) from None


if __name__=='__main__':
    main()
