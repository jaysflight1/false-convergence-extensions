"""Approved, reference-blind collection with persistent conservative cost accounting.

No benchmark reference answers or labels are loaded. Never print input text,
model responses, credentials, or raw SDK exceptions. Real requests require the
explicit --key-file CLI argument; importing this module has no network effects.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
import time
import uuid

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
PUBLIC=ROOT/'experiments/iclr_2027_reasoning_verifier'
WORK=ROOT/'local_analysis/iclr_2027_reasoning_20260924/collection'
SEMANTIC=ROOT/'local_analysis/iclr_2027_semantic_20260923'
MODEL='gpt-6-sol'
INPUT_NANODOLLARS=2500  # Includes the more expensive possible cache-write rate.
OUTPUT_NANODOLLARS=10000
CAP_NANODOLLARS=95_000_000_000
PROMPT_PATH=PUBLIC/'PROMPT.txt'
PROTOCOL_PATH=PUBLIC/'FROZEN_PROTOCOL.json'
SCHEMA={'type':'object','properties':{'probability_correct':{'type':'number','minimum':0,'maximum':1}},
        'required':['probability_correct'],'additionalProperties':False}


def now(): return datetime.now(timezone.utc).isoformat()
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def jhash(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');temp=Path(f.name)
    temp.chmod(0o600);os.replace(temp,path)


class StopCollection(RuntimeError): pass


class WorkspaceLock:
    """Exclude simultaneous collectors for this workspace across processes."""
    def __init__(self,path): self.path=Path(path);self.handle=None

    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.handle=self.path.open('a+')
        self.path.chmod(0o600)
        try: fcntl.flock(self.handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.handle.close();self.handle=None
            raise StopCollection('collection_workspace_already_locked') from None
        return self

    def __exit__(self,*args):
        if self.handle is not None:
            fcntl.flock(self.handle.fileno(),fcntl.LOCK_UN)
            self.handle.close();self.handle=None


class Budget:
    def __init__(self,path,cap=CAP_NANODOLLARS):
        self.path=Path(path);self.cap=cap;self.lock=threading.Lock()
        self.state=json.loads(self.path.read_text()) if self.path.exists() else {'cap_nanodollars':cap,'requests':{}}
        if self.state['cap_nanodollars']!=cap: raise StopCollection('budget_identity_mismatch')
        if any(r['status']=='reserved' for r in self.state['requests'].values()):
            # A process may have died after dispatch. Preserve the entire charge
            # reservation and require explicit investigation rather than double-send.
            raise StopCollection('unresolved_inflight_reservation')

    def spent(self): return sum(r['charged_upper_nanodollars'] for r in self.state['requests'].values())

    def has_case(self,case_id):
        with self.lock:
            return any(r['case_id']==case_id for r in self.state['requests'].values())

    def reserve(self,input_tokens,output_tokens,case_id,attempt):
        if not isinstance(input_tokens,int) or input_tokens<1 or input_tokens>272000:
            raise StopCollection('invalid_or_long_context_input_count')
        # Additional allowance protects against a small count/usage difference.
        amount=(input_tokens+1024)*INPUT_NANODOLLARS+output_tokens*OUTPUT_NANODOLLARS
        with self.lock:
            if self.spent()+amount>self.cap: raise StopCollection('budget_cap_before_dispatch')
            token=uuid.uuid4().hex
            self.state['requests'][token]={'case_id':case_id,'attempt':attempt,'status':'reserved',
                'reserved_nanodollars':amount,'charged_upper_nanodollars':amount,'counted_input_tokens':input_tokens,
                'output_token_cap':output_tokens,'reserved_utc':now()}
            save(self.path,self.state)
        return token

    def settle(self,token,response):
        usage=response.get('usage')
        if not isinstance(usage,dict):
            self.unknown(token,'missing_usage');raise StopCollection('response_missing_usage')
        ni,no=usage.get('input_tokens'),usage.get('output_tokens')
        if type(ni)!=int or type(no)!=int or ni<0 or no<0:
            self.unknown(token,'invalid_usage');raise StopCollection('response_invalid_usage')
        charged=ni*INPUT_NANODOLLARS+no*OUTPUT_NANODOLLARS
        with self.lock:
            r=self.state['requests'][token]
            r.update(status='metered',charged_upper_nanodollars=charged,usage=usage,
                     response_id=response.get('id'),response_status=response.get('status'),settled_utc=now())
            save(self.path,self.state)
            if charged>r['reserved_nanodollars'] or self.spent()>self.cap:
                raise StopCollection('usage_exceeds_reserved_upper_bound')

    def unknown(self,token,reason):
        with self.lock:
            self.state['requests'][token].update(status='unknown_usage',reason=reason,settled_utc=now())
            save(self.path,self.state)

    def summary(self):
        with self.lock:
            rows=list(self.state['requests'].values())
            return {'request_attempts':len(rows),'usage_cost_upper_usd':self.spent()/1e9,
                    'unknown_usage_requests':sum(r['status']=='unknown_usage' for r in rows),
                    'failed_generation_attempts':sum(r['status']=='unknown_usage' or (r['status']=='metered' and r.get('response_status')!='completed') for r in rows),
                    'retry_generation_attempts':len(rows)-len({r['case_id'] for r in rows}),
                    'input_tokens':sum(r.get('usage',{}).get('input_tokens',0) for r in rows),
                    'output_tokens':sum(r.get('usage',{}).get('output_tokens',0) for r in rows),
                    'reasoning_tokens':sum(r.get('usage',{}).get('output_tokens_details',{}).get('reasoning_tokens',0) for r in rows),
                    'cost_basis':'Conservative upper estimate: all input tokens priced at cache-write rate, output at standard rate; unknown requests retain full maximum reservation. Not a provider invoice.'}


def request_payload(record,prompt,output_cap=4096):
    if set(record)!={'transport_id','question','terminal_response'}:
        raise StopCollection('input_allowlist_violation')
    if not all(isinstance(record[k],str) and record[k] for k in record):
        raise StopCollection('invalid_input_field')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',record['transport_id']):
        raise StopCollection('unsafe_transport_id')
    # The random transport ID is solely local bookkeeping and is never sent.
    text=json.dumps({'question':record['question'],'candidate_response':record['terminal_response']},ensure_ascii=False)
    return {'model':MODEL,'instructions':prompt,'input':[{'role':'user','content':text}],
            'reasoning':{'effort':'medium'},'max_output_tokens':output_cap,'store':False,
            'service_tier':'default','tools':[],'truncation':'disabled',
            'text':{'format':{'type':'json_schema','name':'answer_correctness','strict':True,'schema':SCHEMA}}}


def count_payload(payload):
    return {k:v for k,v in payload.items() if k not in ('max_output_tokens','store','service_tier')}


def parse_probability(response):
    if response.get('status')!='completed': raise StopCollection('response_not_completed')
    pieces=[]
    for item in response.get('output',[]):
        if item.get('type')=='message':
            for part in item.get('content',[]):
                if part.get('type')=='refusal': raise StopCollection('verifier_refusal')
                if part.get('type')=='output_text': pieces.append(part.get('text',''))
    try: value=json.loads(''.join(pieces))
    except (ValueError,TypeError): raise StopCollection('invalid_response_json') from None
    if not isinstance(value,dict) or set(value)!={'probability_correct'}:
        raise StopCollection('invalid_response_schema')
    p=value['probability_correct']
    if type(p) not in (int,float) or not math.isfinite(p) or not 0<=p<=1:
        raise StopCollection('invalid_probability')
    return float(p)


def choose_pilot(records):
    longest=sorted(records,key=lambda r:(-(len(r['question'].encode())+len(r['terminal_response'].encode())),r['transport_id']))[:8]
    chosen={r['transport_id'] for r in longest}
    random_order=sorted((r for r in records if r['transport_id'] not in chosen),
                        key=lambda r:hashlib.sha256(('pilot-v1:'+r['transport_id']).encode()).hexdigest())
    return longest+random_order[:20]


def read_key(path):
    text=Path(path).read_text().strip()
    if text.startswith('{'):
        data=json.loads(text);key=data.get('OPENAI_API_KEY') or data.get('api_key')
    elif 'OPENAI_API_KEY=' in text:
        lines=[line.strip().removeprefix('export ') for line in text.split('\n')]
        values=[line.split('=',1)[1].strip().strip('\"\'') for line in lines if line.startswith('OPENAI_API_KEY=')]
        if len(values)!=1: raise StopCollection('ambiguous_key_file')
        key=values[0]
    else: key=text
    if not isinstance(key,str) or not key.startswith('sk-') or any(c.isspace() for c in key):
        raise StopCollection('invalid_api_key_file')
    return key


def prepare():
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700);WORK.chmod(0o700)
    protocol=json.loads(PROTOCOL_PATH.read_text())
    if protocol['model']!=MODEL or protocol['budget']['total_usage_cap_usd']!=95 or protocol['response_schema']!=SCHEMA:
        raise StopCollection('protocol_mismatch')
    original=json.loads((SEMANTIC/'private/independent_verification.json').read_text())
    mapping_path=SEMANTIC/'export/private/mapping.json';input_path=SEMANTIC/'export/remote/inputs.jsonl'
    manifest_path=SEMANTIC/'export/private/manifest.json'
    manifest=json.loads(manifest_path.read_text());mapping=json.loads(mapping_path.read_text())
    if original['status']!='passed' or sha(mapping_path)!=original['verified_file_sha256']['mapping'] or sha(manifest_path)!=original['verified_file_sha256']['export_manifest']:
        raise StopCollection('original_provenance_changed')
    if sha(input_path)!=manifest['inputs_sha256']: raise StopCollection('input_identity_changed')
    with input_path.open() as stream: records=[json.loads(line) for line in stream]
    if len(records)!=1436 or [r['transport_id'] for r in records]!=[r['transport_id'] for r in mapping['rows']]:
        raise StopCollection('cohort_order_mismatch')
    prompt=PROMPT_PATH.read_text()
    for row,mp in zip(records,mapping['rows'],strict=True):
        request_payload(row,prompt)
        if hashlib.sha256(row['question'].encode()).hexdigest()!=mp['question_sha256'] or hashlib.sha256(row['terminal_response'].encode()).hexdigest()!=mp['terminal_response_sha256']:
            raise StopCollection('text_hash_mismatch')
    identity={'protocol_sha256':sha(PROTOCOL_PATH),'prompt_sha256':sha(PROMPT_PATH),
              'source_sha256':sha(__file__),'input_sha256':sha(input_path),'mapping_sha256':sha(mapping_path),
              'model_config':{'model':MODEL,'reasoning':{'effort':'medium'},'max_output_tokens':4096,
                              'retry_max_output_tokens':8192,'prompt_sha256':sha(PROMPT_PATH),
                              'store':False,'service_tier':'default','tools':[],'truncation':'disabled'},
              'transport_order_sha256':jhash([r['transport_id'] for r in records])}
    path=WORK/'identity.json'
    if path.exists():
        if json.loads(path.read_text())['identity']!=identity: raise StopCollection('resume_identity_mismatch')
    else: save(path,{'identity':identity,'identity_sha256':jhash(identity),'frozen_utc':now()})
    return records,prompt,identity


class Collector:
    def __init__(self,client,records,prompt,identity):
        self.client=client;self.records=records;self.prompt=prompt;self.identity=identity
        self.budget=Budget(WORK/'budget_ledger.json');self.stop=threading.Event()

    def count(self,record):
        case=record['transport_id'];path=WORK/'counts'/f'{case}.json'
        payload=request_payload(record,self.prompt)
        digest=jhash(count_payload(payload))
        if path.exists():
            saved=json.loads(path.read_text())
            if saved['payload_sha256']!=digest: raise StopCollection('count_identity_mismatch')
            return saved['input_tokens']
        for attempt in range(2):
            if self.stop.is_set(): raise StopCollection('collection_stopped')
            try:
                value=self.client.responses.input_tokens.count(**count_payload(payload)).input_tokens
                if type(value)!=int or not 0<value<=272000: raise StopCollection('invalid_token_count')
                save(path,{'input_tokens':value,'payload_sha256':digest,'counted_utc':now()})
                return value
            except StopCollection: raise
            except Exception as exc:
                status=getattr(exc,'status_code',None)
                if status in (400,401,403,404) or attempt==1: raise StopCollection('token_count_request_failed') from None
                time.sleep(2)

    def one(self,record):
        case=record['transport_id'];path=WORK/'items'/f'{case}.json'
        if path.exists():
            saved=json.loads(path.read_text())
            if saved['identity_sha256']!=jhash(self.identity) or saved['status']!='complete':
                raise StopCollection('saved_case_identity_mismatch')
            parse_probability(saved['response']);return saved
        if self.budget.has_case(case):
            raise StopCollection('unfinished_prior_case_requires_review')
        counted=self.count(record)
        attempts=[]
        for completion_attempt,cap in enumerate((4096,8192)):
            response=None
            for transport_attempt in range(2):
                if self.stop.is_set(): raise StopCollection('collection_stopped')
                token=self.budget.reserve(counted,cap,case,f'{completion_attempt}:{transport_attempt}')
                try:
                    response=self.client.responses.create(**request_payload(record,self.prompt,cap)).model_dump(mode='json')
                except Exception as exc:
                    status=getattr(exc,'status_code',None)
                    code=getattr(exc,'code',None)
                    self.budget.unknown(token,'transport_or_http_failure')
                    save(WORK/'errors'/f'{token}.json',{'status_code':status,'exception_type':type(exc).__name__,
                         'error_code':code if isinstance(code,str) and len(code)<100 else None,'occurred_utc':now()})
                    if status in (400,401,403,404) or code in ('insufficient_quota','credit_balance_exhausted','organization_spend_limit_exceeded','project_spend_limit_exceeded','organization_usage_limit_exceeded') or transport_attempt==1:
                        raise StopCollection('api_access_billing_or_transport_failure') from None
                    time.sleep(2);continue
                self.budget.settle(token,response)
                save(WORK/'attempts'/f'{token}.json',{'response':response,'case_id':case,'completion_attempt':completion_attempt,
                     'transport_attempt':transport_attempt,'output_cap':cap,'identity_sha256':jhash(self.identity)})
                attempts.append(token)
                break
            if response is None: raise StopCollection('no_response')
            if response.get('status')=='incomplete' and response.get('incomplete_details',{}).get('reason')=='max_output_tokens' and completion_attempt==0:
                continue
            probability=parse_probability(response)
            saved={'status':'complete','probability_correct':probability,'response':response,
                   'attempts':attempts,'completion_retry':completion_attempt,'identity_sha256':jhash(self.identity),
                   'completed_utc':now()}
            save(path,saved);return saved
        raise StopCollection('completion_retry_exhausted')

    def batch(self,records,phase):
        completed=0
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures=[pool.submit(self.one,row) for row in records]
            for future in as_completed(futures):
                try: future.result()
                except Exception:
                    self.stop.set()
                    for f in futures: f.cancel()
                    raise
                completed+=1
                if completed%20==0 or completed==len(records):
                    summary=self.budget.summary()
                    save(WORK/'progress.json',{'phase':phase,'phase_completed':completed,'phase_total':len(records),
                         'updated_utc':now(),'usage':summary})
                    print(json.dumps({'phase':phase,'complete':completed,'total':len(records),
                                      'cost_upper_usd':round(summary['usage_cost_upper_usd'],4)}),flush=True)

    def finalize(self):
        saved=[json.loads((WORK/'items'/f"{r['transport_id']}.json").read_text()) for r in self.records]
        scores=np.asarray([parse_probability(s['response']) for s in saved],dtype=np.float64)
        models=sorted({s['response']['model'] for s in saved})
        if len(models)!=1: raise StopCollection('resolved_model_changed_within_collection')
        if not models[0].startswith(MODEL): raise StopCollection('unexpected_resolved_model')
        path=WORK/'verifier_scores.npz'
        with path.open('wb') as out: np.savez_compressed(out,transport_ids=np.asarray([r['transport_id'] for r in self.records]),probabilities=scores)
        path.chmod(0o600)
        usage=self.budget.summary()
        completion_retries=sum(s['completion_retry'] for s in saved)
        manifest={'status':'complete','n':1436,'incomplete_count':0,'scores_sha256':sha(path),
             'mapping_sha256':self.identity['mapping_sha256'],'input_sha256':self.identity['input_sha256'],
             'model_config':self.identity['model_config'],'resolved_models':models,'identity_sha256':jhash(self.identity),
             'completed_utc':now(),'usage':usage,'failures':usage['failed_generation_attempts'],
             'retries':usage['retry_generation_attempts'],
             'failures_and_retries':{'unresolved_final_case_failures':0,
                                    'completion_retry_cases':completion_retries,
                                    'unknown_usage_requests':usage['unknown_usage_requests'],
                                    'scope':'Aggregate failures/retries count all dispatched generation attempts including technical synthetics. Failures are attempts with unknown usage or non-completed responses; retries are attempts after the first for each case. Completion_retry_cases counts only real cohort cases.'},
             'items_sha256':{r['transport_id']:sha(WORK/'items'/f"{r['transport_id']}.json") for r in self.records}}
        save(WORK/'manifest.json',manifest)
        return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key-file',type=Path)
    parser.add_argument('--stage',choices=['prepare','pilot','collect'],default='prepare')
    args=parser.parse_args()
    try:
        with WorkspaceLock(WORK/'collection.lock'):
            run(args)
    except StopCollection as exc:
        if str(exc)!='collection_workspace_already_locked':
            save(WORK/'stop_status.json',{'status':'stopped','reason':str(exc),'utc':now()})
        print(json.dumps({'status':'stopped','reason':str(exc)}),flush=True)
        raise SystemExit(2) from None
    except Exception as exc:
        save(WORK/'stop_status.json',{'status':'stopped','reason':'unexpected_local_error','exception_type':type(exc).__name__,'utc':now()})
        print(json.dumps({'status':'stopped','reason':'unexpected_local_error','exception_type':type(exc).__name__}),flush=True)
        raise SystemExit(2) from None


def run(args):
    records,prompt,identity=prepare()
    if args.stage=='prepare':
        print(json.dumps({'status':'prepared','n':len(records),'identity_sha256':jhash(identity)}));return
    if args.key_file is None: raise StopCollection('key_file_required')
    import openai
    client=openai.OpenAI(api_key=read_key(args.key_file),base_url='https://api.openai.com/v1',
                         max_retries=0,timeout=240.)
    collector=Collector(client,records,prompt,identity)
    try:
        synthetics=[{'transport_id':'synthetic_correct','question':'What is 2 + 2?','terminal_response':'4'},
                    {'transport_id':'synthetic_incorrect','question':'What is 2 + 2?','terminal_response':'5'}]
        collector.batch(synthetics,'synthetic_access')
        pilot=choose_pilot(records)
        collector.batch(pilot,'technical_pilot')
        pilot_saved=[json.loads((WORK/'items'/f"{r['transport_id']}.json").read_text()) for r in pilot]
        retries=sum(s['completion_retry'] for s in pilot_saved)
        passed=len(pilot_saved)==28 and retries<=2
        save(WORK/'pilot.json',{'status':'passed' if passed else 'failed','n':28,'first_attempt_incomplete_count':retries,
            'all_final_outputs_valid':True,'no_labels_or_probe_scores_accessed':True,'usage':collector.budget.summary(),
            'pilot_ids':[r['transport_id'] for r in pilot],'completed_utc':now()})
        if not passed: raise StopCollection('technical_pilot_gate_failed')
        if args.stage=='pilot':
            print(json.dumps({'status':'pilot_passed','usage':collector.budget.summary()}));return
        collector.batch(records,'full_collection')
        manifest=collector.finalize()
        print(json.dumps({'status':'complete','n':manifest['n'],'usage':manifest['usage']}),flush=True)
    finally: client.close()


if __name__=='__main__': main()
