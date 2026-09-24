"""Synthetic collection fixtures and independent tamper-detection tests."""
from copy import deepcopy
from datetime import datetime,timedelta,timezone
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from src.iclr_reasoning_collector import verify_collection as audit


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


class Fixture:
    def __init__(self,root,n=32):
        self.root=Path(root);self.collection=self.root/'collection';self.collection.mkdir()
        (self.collection/'collection.lock').touch()
        self.protocol=self.root/'protocol.json';self.prompt=self.root/'prompt.txt';self.source=self.root/'collector.py'
        write(self.protocol,audit.read_json(audit.PUBLIC/'FROZEN_PROTOCOL.json'))
        self.prompt.write_text('Synthetic fixed instructions.');self.source.write_text('# synthetic frozen source\n')
        self.records=[dict(transport_id=f'case_{i:04}',question='Synthetic question '+('x'*(i+1)),terminal_response='Synthetic candidate') for i in range(n)]
        self.ids=[r['transport_id'] for r in self.records]
        self.export=self.root/'inputs.jsonl';self.export.write_text(''.join(json.dumps(r)+'\n' for r in self.records))
        self.mapping=self.root/'mapping.json'
        write(self.mapping,{'rows':[{'transport_id':r['transport_id'],'question_sha256':hashlib.sha256(r['question'].encode()).hexdigest(),
            'terminal_response_sha256':hashlib.sha256(r['terminal_response'].encode()).hexdigest()} for r in self.records]})
        self.export_manifest=self.root/'export_manifest.json'
        write(self.export_manifest,{'inputs_sha256':audit.digest(self.export),'mapping_sha256':audit.digest(self.mapping)})
        self.original=self.root/'original.json'
        write(self.original,{'status':'passed','verified_file_sha256':{'mapping':audit.digest(self.mapping),'export_manifest':audit.digest(self.export_manifest)}})
        config={'model':'gpt-6-sol','reasoning':{'effort':'medium'},'max_output_tokens':4096,'retry_max_output_tokens':8192,
            'prompt_sha256':audit.digest(self.prompt),'store':False,'service_tier':'default','tools':[],'truncation':'disabled'}
        identity={'protocol_sha256':audit.digest(self.protocol),'prompt_sha256':audit.digest(self.prompt),
            'source_sha256':audit.digest(self.source),'input_sha256':audit.digest(self.export),'mapping_sha256':audit.digest(self.mapping),
            'model_config':config,'transport_order_sha256':audit.canonical_hash(self.ids)}
        self.identity_hash=audit.canonical_hash(identity);self.time=datetime(2026,9,24,tzinfo=timezone.utc)
        write(self.collection/'identity.json',{'identity':identity,'identity_sha256':self.identity_hash,'frozen_utc':self.tick()})
        self.requests={};self.items={};self.counter=0
        pilot_ids=audit.predicted_pilot(self.records)
        real={r['transport_id']:r for r in self.records}
        self.retry_case=pilot_ids[0];self.unknown_case=pilot_ids[1]
        for r in audit.SYNTHETICS+[real[k] for k in pilot_ids]:self.case(r)
        self.pilot_end=self.tick()
        pilot_retry=sum(self.items[k]['completion_retry'] for k in pilot_ids)
        write(self.collection/'pilot.json',{'status':'passed','n':28,'first_attempt_incomplete_count':pilot_retry,
            'all_final_outputs_valid':True,'no_labels_or_probe_scores_accessed':True,'usage':audit.recompute_usage(self.requests),
            'pilot_ids':pilot_ids,'completed_utc':self.pilot_end})
        for r in self.records:
            if r['transport_id'] not in pilot_ids:self.case(r)
        write(self.collection/'budget_ledger.json',{'cap_nanodollars':audit.CAP,'requests':self.requests})
        self.n=n;self.config=config
        self.finish()

    def tick(self):
        self.time+=timedelta(seconds=1)
        return self.time.isoformat()

    def attempt(self,case,generation,transport,status='completed'):
        self.counter+=1;token=f'{self.counter:032x}';cap=(4096,8192,32768)[generation]
        reserved=(100+1024)*audit.INPUT_RATE+cap*audit.OUTPUT_RATE
        r={'case_id':case,'attempt':f'{generation}:{transport}','status':'reserved','reserved_nanodollars':reserved,
           'charged_upper_nanodollars':reserved,'counted_input_tokens':100,'output_token_cap':cap,'reserved_utc':self.tick()}
        if status=='unknown_usage':
            r.update(status='unknown_usage',reason='transport_or_http_failure',settled_utc=self.tick())
            write(self.collection/'errors'/f'{token}.json',{'status_code':500,'exception_type':'SyntheticError','error_code':None,'occurred_utc':self.tick()})
            response=None
        else:
            output=cap if status=='incomplete' else 200
            response={'id':'resp_'+token,'model':'gpt-6-sol','status':status,'instructions':self.prompt.read_text(),
                'max_output_tokens':cap,'store':False,'service_tier':'default','tools':[],'truncation':'disabled',
                'reasoning':{'effort':'medium'},'text':{'format':{'type':'json_schema','name':'answer_correctness','strict':True,'schema_':audit.SCHEMA,'description':None}},
                'incomplete_details':{'reason':'max_output_tokens'} if status=='incomplete' else None,
                'usage':{'input_tokens':100,'output_tokens':output,'total_tokens':100+output,'output_tokens_details':{'reasoning_tokens':100}},
                'output':[{'type':'message','content':[{'type':'output_text','text':'{"probability_correct":0.6}'}]}]}
            charged=100*audit.INPUT_RATE+output*audit.OUTPUT_RATE
            r.update(status='metered',charged_upper_nanodollars=charged,usage=response['usage'],response_id=response['id'],response_status=status,settled_utc=self.tick())
            write(self.collection/'attempts'/f'{token}.json',{'response':response,'case_id':case,'completion_attempt':generation,
                'transport_attempt':transport,'output_cap':cap,'identity_sha256':self.identity_hash})
        self.requests[token]=r
        return token,response

    def case(self,row):
        case=row['transport_id']
        write(self.collection/'counts'/f'{case}.json',{'input_tokens':100,
            'payload_sha256':audit.count_payload_hash(row,self.prompt.read_text(),'gpt-6-sol'),'counted_utc':self.tick()})
        attempts=[]
        if case==self.unknown_case:
            self.attempt(case,0,0,'unknown_usage');token,response=self.attempt(case,0,1)
        elif case==self.retry_case:
            token,_=self.attempt(case,0,0,'incomplete');attempts.append(token);token,response=self.attempt(case,1,0)
        else:
            token,response=self.attempt(case,0,0)
        attempts.append(token)
        item={'status':'complete','probability_correct':.6,'response':response,'attempts':attempts,
            'completion_retry':int(case==self.retry_case),'identity_sha256':self.identity_hash,'completed_utc':self.tick()}
        self.items[case]=item;write(self.collection/'items'/f'{case}.json',item)

    def finish(self):
        np.savez_compressed(self.collection/'verifier_scores.npz',transport_ids=np.asarray(self.ids),
                            probabilities=np.asarray([self.items[k]['probability_correct'] for k in self.ids],dtype=np.float64))
        usage=audit.recompute_usage(self.requests)
        manifest={'status':'complete','n':self.n,'incomplete_count':0,'scores_sha256':audit.digest(self.collection/'verifier_scores.npz'),
            'mapping_sha256':audit.digest(self.mapping),'input_sha256':audit.digest(self.export),'model_config':self.config,
            'resolved_models':['gpt-6-sol'],'identity_sha256':self.identity_hash,'completed_utc':self.tick(),'usage':usage,
            'failures':usage['failed_generation_attempts'],'retries':usage['retry_generation_attempts'],
            'failures_and_retries':{'unresolved_final_case_failures':0,'completion_retry_cases':1,'unknown_usage_requests':1},
            'items_sha256':{k:audit.digest(self.collection/'items'/f'{k}.json') for k in self.ids}}
        write(self.collection/'manifest.json',manifest)

    def audit(self):
        return audit.audit_collection(self.collection,self.export,self.mapping,self.export_manifest,self.original,
                self.protocol,self.prompt,self.source,expected_n=self.n)

    def mutate(self,path,callback):
        p=self.collection/path;r=audit.read_json(p);callback(r);write(p,r)


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.fixture=Fixture(self.temp.name)

    def tearDown(self):self.temp.cleanup()

    def test_complete_fixture_with_both_retry_types_passes(self):
        result=self.fixture.audit()
        self.assertEqual(result['status'],'passed');self.assertEqual(result['n'],32)
        self.assertEqual(result['metered_attempts'],35);self.assertEqual(result['unknown_usage_attempts'],1)
        self.assertEqual(result['usage']['request_attempts'],36);self.assertEqual(result['usage']['retry_generation_attempts'],2)
        self.assertEqual(result['usage']['failed_generation_attempts'],2)
        self.assertEqual(result['completion_retry_cases'],1)
        self.assertNotIn('case_0000',json.dumps(result));self.assertNotIn('Synthetic candidate',json.dumps(result))

    def test_live_collection_lock_refuses_read(self):
        with (self.fixture.collection/'collection.lock').open('r') as handle:
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaisesRegex(audit.AuditError,'still_running'):self.fixture.audit()

    def test_incomplete_manifest_refused(self):
        self.fixture.mutate('manifest.json',lambda r:r.update(status='running'))
        with self.assertRaisesRegex(audit.AuditError,'incomplete_cohort'):self.fixture.audit()

    def test_score_mismatch_even_when_npz_hash_updated(self):
        p=self.fixture.collection/'verifier_scores.npz'
        np.savez_compressed(p,transport_ids=np.asarray(self.fixture.ids),probabilities=np.full(32,.7))
        self.fixture.mutate('manifest.json',lambda r:r.update(scores_sha256=audit.digest(p)))
        with self.assertRaisesRegex(audit.AuditError,'disagrees_with_responses'):self.fixture.audit()

    def test_score_order_tampering(self):
        p=self.fixture.collection/'verifier_scores.npz'
        np.savez_compressed(p,transport_ids=np.asarray(list(reversed(self.fixture.ids))),probabilities=np.full(32,.6))
        self.fixture.mutate('manifest.json',lambda r:r.update(scores_sha256=audit.digest(p)))
        with self.assertRaisesRegex(audit.AuditError,'score_order'):self.fixture.audit()

    def test_item_hash_tampering(self):
        case=self.fixture.ids[0]
        self.fixture.mutate(f'items/{case}.json',lambda r:r.update(completed_utc='2026-09-24T00:00:00+00:00'))
        with self.assertRaisesRegex(audit.AuditError,'item_file_hash'):self.fixture.audit()

    def test_extra_case_file(self):
        write(self.fixture.collection/'items/orphan.json',{})
        with self.assertRaisesRegex(audit.AuditError,'orphan_case_file'):self.fixture.audit()

    def test_missing_attempt_file(self):
        next((self.fixture.collection/'attempts').glob('*.json')).unlink()
        with self.assertRaisesRegex(audit.AuditError,'orphan_attempt_file'):self.fixture.audit()

    def test_duplicate_response_id_even_with_ledger_changed(self):
        tokens=[k for k,r in self.fixture.requests.items() if r['status']=='metered']
        first,second=tokens[:2]
        rid=self.fixture.requests[first]['response_id']
        self.fixture.mutate(f'attempts/{second}.json',lambda r:r['response'].update(id=rid))
        self.fixture.mutate('budget_ledger.json',lambda r:r['requests'][second].update(response_id=rid))
        with self.assertRaisesRegex(audit.AuditError,'duplicate_response_id'):self.fixture.audit()

    def test_unknown_charge_cannot_be_released(self):
        token=next(k for k,r in self.fixture.requests.items() if r['status']=='unknown_usage')
        self.fixture.mutate('budget_ledger.json',lambda r:r['requests'][token].update(charged_upper_nanodollars=0))
        with self.assertRaisesRegex(audit.AuditError,'reservation_released'):self.fixture.audit()

    def test_metered_charge_tampering(self):
        token=next(k for k,r in self.fixture.requests.items() if r['status']=='metered')
        self.fixture.mutate('budget_ledger.json',lambda r:r['requests'][token].update(charged_upper_nanodollars=1))
        with self.assertRaisesRegex(audit.AuditError,'metered_charge_mismatch'):self.fixture.audit()

    def test_final_usage_summary_tampering(self):
        self.fixture.mutate('manifest.json',lambda r:r['usage'].update(input_tokens=0))
        with self.assertRaisesRegex(audit.AuditError,'usage_summary_mismatch'):self.fixture.audit()

    def test_retry_not_justified_by_limit_failure(self):
        token=next(k for k,r in self.fixture.requests.items() if r['response_status']=='incomplete')
        self.fixture.mutate(f'attempts/{token}.json',lambda r:r['response']['incomplete_details'].update(reason='other'))
        with self.assertRaisesRegex(audit.AuditError,'unpermitted_completion_retry'):self.fixture.audit()

    def test_unresolved_reservation_refused(self):
        token=next(iter(self.fixture.requests))
        self.fixture.mutate('budget_ledger.json',lambda r:r['requests'][token].update(status='reserved'))
        with self.assertRaisesRegex(audit.AuditError,'unsettled_or_invalid'):self.fixture.audit()

    def test_count_payload_tampering(self):
        case=self.fixture.ids[0]
        self.fixture.mutate(f'counts/{case}.json',lambda r:r.update(payload_sha256='0'*64))
        with self.assertRaisesRegex(audit.AuditError,'count_payload'):self.fixture.audit()

    def test_frozen_source_change_refused(self):
        self.fixture.source.write_text('changed source')
        with self.assertRaisesRegex(audit.AuditError,'frozen_source'):self.fixture.audit()

    def test_pilot_selection_tampering(self):
        self.fixture.mutate('pilot.json',lambda r:r['pilot_ids'].reverse())
        with self.assertRaisesRegex(audit.AuditError,'pilot_selection'):self.fixture.audit()

    def test_response_config_tampering(self):
        token=next(k for k,r in self.fixture.requests.items() if r['status']=='metered')
        self.fixture.mutate(f'attempts/{token}.json',lambda r:r['response'].update(store=True))
        with self.assertRaisesRegex(audit.AuditError,'echoed_configuration'):self.fixture.audit()

    def test_probability_duplicate_fields_and_boolean_refused(self):
        r=deepcopy(self.fixture.items[self.fixture.ids[0]]['response'])
        for text in ['{"probability_correct":0.6,"probability_correct":0.6}','{"probability_correct":true}',
                     '{"probability_correct":NaN}']:
            r['output'][0]['content'][0]['text']=text
            with self.assertRaises(audit.AuditError):audit.probability(r)

    def test_historical_reservation_peak_is_checked_before_later_refunds(self):
        with self.assertRaisesRegex(audit.AuditError,'historical_budget_cap'):
            audit.check_budget_events([(1,0,70),(2,0,70),(3,1,-60),(4,1,-60)],20,100)
        self.assertEqual(audit.check_budget_events([(1,0,70),(2,1,-60),(3,0,70),(4,1,-60)],20,100),80)
        with self.assertRaisesRegex(audit.AuditError,'event_sum'):
            audit.check_budget_events([(1,0,70),(2,1,-60)],5,100)


class AmendedFixture(Fixture):
    """Complete v2: stopped double-exhaustion plus a later third-tier case.

    The later case includes an ambiguous third-tier transport request, so its
    full 32,768-token reservation must remain charged despite eventual success.
    Only synthetic files are created; the collector is never imported or run.
    """
    def __init__(self,root):
        super().__init__(root)
        pilot=set(audit.predicted_pilot(self.records))
        later=[k for k in self.ids if k not in pilot][:3]
        self.exhausted,self.new_third,self.new_plain=later
        for case in later:
            self.items.pop(case);(self.collection/'items'/f'{case}.json').unlink()
            for token in [k for k,r in self.requests.items() if r['case_id']==case]:
                self.requests.pop(token);(self.collection/'attempts'/f'{token}.json').unlink()
        self.pre_exhausted_tokens=[]
        for generation in (0,1):
            token,_=self.attempt(self.exhausted,generation,0,'incomplete')
            self.pre_exhausted_tokens.append(token)
        self.before=deepcopy(self.requests)
        write(self.collection/'budget_ledger.json',{'cap_nanodollars':audit.CAP,'requests':self.requests})
        (self.collection/'pre_completion_amendment_budget_ledger.json').write_bytes((self.collection/'budget_ledger.json').read_bytes())
        (self.collection/'pre_completion_amendment_pilot.json').write_bytes((self.collection/'pilot.json').read_bytes())
        self.amendment_path=self.root/'amendment.json';self.amendment_source=self.root/'resume_v2.py'
        self.amendment_source.write_text('# synthetic frozen completion wrapper\n')
        amendment=audit.read_json(audit.PUBLIC/'COMPLETION_AMENDMENT_V2.json')
        amendment.update(recorded_utc=self.tick(),parent_identity_sha256=self.identity_hash,
            original_protocol_sha256=audit.digest(self.protocol),original_prompt_sha256=audit.digest(self.prompt),
            original_collector_source_sha256=audit.digest(self.source),research_cases_complete_at_amendment=self.n-3,
            technical_synthetic_cases_complete_at_amendment=2,double_exhausted_cases_at_amendment=1,
            conservative_usage_upper_usd_at_amendment=sum(r['charged_upper_nanodollars'] for r in self.before.values())/1e9)
        write(self.amendment_path,amendment)
        snapshot={'created_utc':self.tick(),'parent_identity_sha256':self.identity_hash,
            'ledger_sha256':audit.digest(self.collection/'pre_completion_amendment_budget_ledger.json'),
            'items_sha256':{p.name:audit.digest(p) for p in (self.collection/'items').glob('*.json')},
            'amendment_sha256':audit.digest(self.amendment_path)}
        write(self.collection/'pre_completion_amendment_snapshot.json',snapshot)
        identity={'parent_identity_sha256':self.identity_hash,'parent_identity_file_sha256':audit.digest(self.collection/'identity.json'),
            'amendment_sha256':audit.digest(self.amendment_path),'source_sha256':audit.digest(self.amendment_source),
            'snapshot_sha256':audit.digest(self.collection/'pre_completion_amendment_snapshot.json'),
            'pre_amendment_ledger_sha256':audit.digest(self.collection/'pre_completion_amendment_budget_ledger.json'),
            'pre_amendment_pilot_sha256':audit.digest(self.collection/'pre_completion_amendment_pilot.json')}
        self.amendment_identity=audit.canonical_hash(identity);self.amendment_frozen=self.tick()
        write(self.collection/'completion_amendment_identity.json',{'identity':identity,
            'identity_sha256':self.amendment_identity,'frozen_utc':self.amendment_frozen})
        self.post_tokens=[]
        token,response=self.amended_attempt(self.exhausted,2,0)
        self.save_amended_item(self.exhausted,self.pre_exhausted_tokens+[token],response,2)
        tokens=[]
        for generation in (0,1):
            token,_=self.amended_attempt(self.new_third,generation,0,'incomplete');tokens.append(token)
        self.third_unknown,_=self.amended_attempt(self.new_third,2,0,'unknown_usage')
        token,response=self.amended_attempt(self.new_third,2,1);tokens.append(token)
        self.save_amended_item(self.new_third,tokens,response,2)
        token,response=self.amended_attempt(self.new_plain,0,0)
        self.save_amended_item(self.new_plain,[token],response,0)
        write(self.collection/'budget_ledger.json',{'cap_nanodollars':audit.CAP,'requests':self.requests})
        self.finish()
        manifest=audit.read_json(self.collection/'manifest.json')
        manifest['completion_amendment']={'amendment_sha256':audit.digest(self.amendment_path),
            'identity_sha256':self.amendment_identity,'identity_file_sha256':audit.digest(self.collection/'completion_amendment_identity.json'),
            'source_sha256':audit.digest(self.amendment_source),'parent_identity_sha256':self.identity_hash,
            'additional_max_output_tokens':32768,'research_cases_complete_at_amendment':self.n-3,
            'scientific_analysis_protocol_changed':False,'amended_case_count':2,
            'preserved_pre_amendment_items':len(snapshot['items_sha256']),'pre_amendment_item_hashes_preserved':True}
        manifest['failures_and_retries'].update(completion_retry_cases=3,completion_retry_generation_attempts=5,
            additional_32768_completion_cases=2,unknown_usage_requests=2)
        write(self.collection/'manifest.json',manifest)

    def amended_attempt(self,case,generation,transport,status='completed'):
        token,response=self.attempt(case,generation,transport,status);self.post_tokens.append(token)
        if response is not None:
            self.mutate(f'attempts/{token}.json',lambda r:r.update(completion_amendment_identity_sha256=self.amendment_identity))
        return token,response

    def save_amended_item(self,case,tokens,response,generation):
        item={'status':'complete','probability_correct':.6,'response':response,'attempts':tokens,
            'completion_retry':generation,'identity_sha256':self.identity_hash,'completed_utc':self.tick(),
            'completion_amendment_identity_sha256':self.amendment_identity}
        self.items[case]=item;write(self.collection/'items'/f'{case}.json',item)

    def audit(self):
        return audit.audit_collection(self.collection,self.export,self.mapping,self.export_manifest,self.original,
            self.protocol,self.prompt,self.source,expected_n=self.n,
            amendment_path=self.amendment_path,amendment_source_path=self.amendment_source)

    def refresh_item_hash(self,case):
        self.mutate('manifest.json',lambda r:r['items_sha256'].update({case:audit.digest(self.collection/'items'/f'{case}.json')}))

    def rebind_snapshot(self):
        """Test malicious structural change even when its envelope is rehashed."""
        p=self.collection/'completion_amendment_identity.json';record=audit.read_json(p)
        record['identity']['snapshot_sha256']=audit.digest(self.collection/'pre_completion_amendment_snapshot.json')
        record['identity_sha256']=audit.canonical_hash(record['identity']);write(p,record)
        self.mutate('manifest.json',lambda r:r['completion_amendment'].update(identity_sha256=record['identity_sha256'],identity_file_sha256=audit.digest(p)))


class AmendmentIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.fixture=AmendedFixture(self.temp.name)
    def tearDown(self):self.temp.cleanup()

    def test_complete_v2_preserves_snapshot_and_counts_cases_separately(self):
        result=self.fixture.audit()
        self.assertTrue(result['completion_amendment_validated'])
        self.assertEqual(result['pre_amendment_items_preserved'],31)
        self.assertEqual(result['pre_amendment_research_items_preserved'],29)
        self.assertEqual(result['completion_retry_cases'],3)
        self.assertEqual(result['completion_retry_generation_attempts'],5)
        self.assertEqual(result['additional_32768_completion_cases'],2)
        self.assertEqual(result['unknown_usage_attempts'],2)
        self.assertNotIn('case_0000',json.dumps(result));self.assertNotIn('Synthetic candidate',json.dumps(result))

    def test_completed_original_item_cannot_change_even_if_final_hash_repaired(self):
        case=self.fixture.retry_case
        self.fixture.mutate(f'items/{case}.json',lambda r:r.update(completed_utc=self.fixture.tick()))
        self.fixture.refresh_item_hash(case)
        with self.assertRaisesRegex(audit.AuditError,'pre_amendment_completed_item_changed'):self.fixture.audit()

    def test_original_ledger_is_immutable(self):
        token=next(iter(self.fixture.before))
        self.fixture.mutate('budget_ledger.json',lambda r:r['requests'][token].update(charged_upper_nanodollars=0))
        with self.assertRaisesRegex(audit.AuditError,'original_request_ledger_changed'):self.fixture.audit()

    def test_original_archived_ledger_binding(self):
        self.fixture.mutate('pre_completion_amendment_budget_ledger.json',lambda r:r.update(cap_nanodollars=0))
        with self.assertRaisesRegex(audit.AuditError,'archived_evidence_changed'):self.fixture.audit()

    def test_original_pilot_is_immutable(self):
        self.fixture.mutate('pilot.json',lambda r:r.update(completed_utc=self.fixture.tick()))
        with self.assertRaisesRegex(audit.AuditError,'archived_evidence_changed'):self.fixture.audit()

    def test_amended_source_is_bound(self):
        self.fixture.amendment_source.write_text('changed source')
        with self.assertRaisesRegex(audit.AuditError,'source_or_policy_changed'):self.fixture.audit()

    def test_amendment_does_not_allow_a_larger_limit(self):
        a=audit.read_json(self.fixture.amendment_path);a['additional_max_output_tokens']=65536;write(self.fixture.amendment_path,a)
        with self.assertRaisesRegex(audit.AuditError,'configuration_mismatch'):self.fixture.audit()

    def test_amended_case_count_is_not_additional_generation_count(self):
        self.fixture.mutate('manifest.json',lambda r:r['failures_and_retries'].update(completion_retry_cases=5))
        with self.assertRaisesRegex(audit.AuditError,'failure_retry_breakdown'):self.fixture.audit()

    def test_amended_generation_count_must_include_both_extra_tiers(self):
        self.fixture.mutate('manifest.json',lambda r:r['failures_and_retries'].update(completion_retry_generation_attempts=3))
        with self.assertRaisesRegex(audit.AuditError,'amended_retry_case_or_generation'):self.fixture.audit()

    def test_third_tier_metadata_count_is_recomputed(self):
        self.fixture.mutate('manifest.json',lambda r:r['completion_amendment'].update(amended_case_count=1))
        with self.assertRaisesRegex(audit.AuditError,'amended_retry_case_or_generation'):self.fixture.audit()

    def test_third_tier_requires_second_failure_to_be_token_exhaustion(self):
        token=next(k for k,r in self.fixture.requests.items() if r['case_id']==self.fixture.new_third and r['attempt']=='1:0')
        self.fixture.mutate(f'attempts/{token}.json',lambda r:r['response']['incomplete_details'].update(reason='content_filter'))
        with self.assertRaisesRegex(audit.AuditError,'unpermitted_completion_retry'):self.fixture.audit()

    def test_third_tier_cap_and_reservation_are_not_original_retry_cap(self):
        token=self.fixture.post_tokens[0]
        self.fixture.mutate('budget_ledger.json',lambda r:r['requests'][token].update(output_token_cap=8192))
        with self.assertRaisesRegex(audit.AuditError,'reservation_amount_or_token_cap'):self.fixture.audit()

    def test_all_post_amendment_metered_attempts_bind_wrapper_identity(self):
        token=next(k for k in self.fixture.post_tokens if self.fixture.requests[k]['attempt']=='0:0')
        self.fixture.mutate(f'attempts/{token}.json',lambda r:r.pop('completion_amendment_identity_sha256'))
        with self.assertRaisesRegex(audit.AuditError,'amended_attempt_lineage'):self.fixture.audit()

    def test_new_item_requires_amendment_identity_even_on_first_limit(self):
        case=self.fixture.new_plain
        self.fixture.mutate(f'items/{case}.json',lambda r:r.pop('completion_amendment_identity_sha256'))
        self.fixture.refresh_item_hash(case)
        with self.assertRaisesRegex(audit.AuditError,'amended_item_lineage'):self.fixture.audit()

    def test_no_paid_request_before_amendment_freeze(self):
        token=self.fixture.post_tokens[0]
        before=(datetime.fromisoformat(self.fixture.amendment_frozen)-timedelta(seconds=1)).isoformat()
        self.fixture.mutate('budget_ledger.json',lambda r:r['requests'][token].update(reserved_utc=before))
        with self.assertRaisesRegex(audit.AuditError,'amended_request_before_freeze'):self.fixture.audit()

    def test_original_attempt_cannot_be_retagged_as_amended(self):
        token=self.fixture.pre_exhausted_tokens[0]
        self.fixture.mutate(f'attempts/{token}.json',lambda r:r.update(completion_amendment_identity_sha256=self.fixture.amendment_identity))
        with self.assertRaisesRegex(audit.AuditError,'original_attempt_has_amended_lineage'):self.fixture.audit()

    def test_manifest_cannot_omit_existing_amendment(self):
        self.fixture.mutate('manifest.json',lambda r:r.pop('completion_amendment'))
        with self.assertRaisesRegex(audit.AuditError,'undeclared_completion_amendment'):self.fixture.audit()

    def test_unknown_third_tier_transport_keeps_full_reservation(self):
        token=self.fixture.third_unknown
        self.fixture.mutate('budget_ledger.json',lambda r:r['requests'][token].update(charged_upper_nanodollars=0))
        with self.assertRaisesRegex(audit.AuditError,'unknown_usage_reservation_released'):self.fixture.audit()

    def test_snapshot_filenames_cannot_escape_items_directory_even_if_rehashed(self):
        self.fixture.mutate('pre_completion_amendment_snapshot.json',lambda r:r['items_sha256'].update({'../identity.json':'0'*64}))
        self.fixture.rebind_snapshot()
        with self.assertRaisesRegex(audit.AuditError,'invalid_pre_amendment_snapshot_filename'):self.fixture.audit()

    def test_complete_original_case_cannot_be_regenerated(self):
        self.fixture.amended_attempt(self.fixture.retry_case,2,0)
        write(self.fixture.collection/'budget_ledger.json',{'cap_nanodollars':audit.CAP,'requests':self.fixture.requests})
        # Keep the manifest later than the unauthorized extra attempt, so the
        # preservation check, not a trivial end-time check, detects the issue.
        self.fixture.mutate('manifest.json',lambda r:r.update(completed_utc=self.fixture.tick()))
        with self.assertRaisesRegex(audit.AuditError,'completed_pre_amendment_case_regenerated'):self.fixture.audit()

    def test_amended_npz_still_must_equal_raw_response_probabilities(self):
        p=self.fixture.collection/'verifier_scores.npz'
        np.savez_compressed(p,transport_ids=np.asarray(self.fixture.ids),probabilities=np.full(32,.7))
        self.fixture.mutate('manifest.json',lambda r:r.update(scores_sha256=audit.digest(p)))
        with self.assertRaisesRegex(audit.AuditError,'disagrees_with_responses'):self.fixture.audit()


if __name__=='__main__':unittest.main()
