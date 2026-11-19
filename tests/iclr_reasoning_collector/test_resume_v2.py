"""Synthetic, zero-network tests for the explicit third-tier completion amendment."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.iclr_reasoning_collector import collect as core
from src.iclr_reasoning_collector import resume_v2 as resume


def response(status='completed',cap=4096,number=1):
    return {'id':f'resp_synthetic_{number}','model':core.MODEL,'status':status,
            'incomplete_details':{'reason':'max_output_tokens'} if status=='incomplete' else None,
            'usage':{'input_tokens':100,'output_tokens':cap if status=='incomplete' else 100,
                     'output_tokens_details':{'reasoning_tokens':90}},
            'output':[{'type':'message','content':[{'type':'output_text','text':'{"probability_correct":0.4}'}]}]}


class Client:
    def __init__(self,outputs,state=None,timeout=240):
        self.state=state or {'outputs':list(outputs),'calls':[],'options':[]}
        self.timeout=timeout
        self.responses=SimpleNamespace(create=self.create,input_tokens=SimpleNamespace(count=lambda **kw:SimpleNamespace(input_tokens=100)))
    def with_options(self,**kwargs):
        self.state['options'].append(kwargs)
        return Client([],state=self.state,timeout=kwargs['timeout'])
    def create(self,**kwargs):
        self.state['calls'].append({'timeout':self.timeout,'payload':kwargs})
        result=self.state['outputs'].pop(0)
        if isinstance(result,Exception):raise result
        return SimpleNamespace(model_dump=lambda mode:result)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.work=Path(self.temp.name)
        self.patch=patch.object(core,'WORK',self.work);self.patch.start()
        self.row={'transport_id':'synthetic_case','question':'Question','terminal_response':'Response'}
        self.identity={'frozen':'synthetic'}
        self.amendment={'additional_request_timeout_seconds':900}
        self.amendment_record={'identity_sha256':'synthetic_amendment','identity':{}}
    def tearDown(self):self.patch.stop();self.temp.cleanup()
    def new(self,client):
        return resume.CompletionCollector(client,[self.row],'prompt',self.identity,self.amendment,self.amendment_record)
    def original_exhausted(self):
        client=Client([response('incomplete',4096,1),response('incomplete',8192,2)])
        old=core.Collector(client,[self.row],'prompt',self.identity)
        with self.assertRaises(core.StopCollection):old.one(self.row)
        return json.loads((self.work/'budget_ledger.json').read_text())['requests']

    def test_original_double_exhaustion_resumes_only_additional_tier(self):
        before=self.original_exhausted();client=Client([response(number=3)])
        saved=self.new(client).one(self.row)
        self.assertEqual(saved['completion_retry'],2)
        self.assertEqual(len(saved['attempts']),3)
        self.assertEqual(len(client.state['calls']),1)
        self.assertEqual(client.state['calls'][0]['payload']['max_output_tokens'],32768)
        self.assertEqual(client.state['calls'][0]['timeout'],900)
        after=json.loads((self.work/'budget_ledger.json').read_text())['requests']
        self.assertTrue(all(after[k]==r for k,r in before.items()))

    def test_new_case_follows_all_three_caps_and_timeout_routing(self):
        client=Client([response('incomplete',4096,1),response('incomplete',8192,2),response(number=3)])
        saved=self.new(client).one(self.row)
        self.assertEqual(saved['completion_retry'],2)
        self.assertEqual([r['payload']['max_output_tokens'] for r in client.state['calls']],[4096,8192,32768])
        self.assertEqual([r['timeout'] for r in client.state['calls']],[240,240,900])
        self.assertEqual(client.state['options'],[{'timeout':900,'max_retries':0}])
        payloads=[core.count_payload(r['payload']) for r in client.state['calls']]
        self.assertEqual(payloads[0],payloads[1]);self.assertEqual(payloads[1],payloads[2])

    def test_completed_score_never_resent_or_modified(self):
        old=core.Collector(Client([response()]),[self.row],'prompt',self.identity);old.one(self.row)
        path=self.work/'items/synthetic_case.json';before=path.read_bytes()
        client=Client([]);self.new(client).one(self.row)
        self.assertEqual(path.read_bytes(),before);self.assertEqual(client.state['calls'],[])

    def test_new_case_success_uses_only_original_cap(self):
        client=Client([response()]);saved=self.new(client).one(self.row)
        self.assertEqual(saved['completion_retry'],0);self.assertEqual(len(client.state['calls']),1)
        self.assertEqual(client.state['calls'][0]['timeout'],240)

    def test_last_tier_exhaustion_halts_without_dropping_case(self):
        self.original_exhausted();client=Client([response('incomplete',32768,3)])
        with self.assertRaisesRegex(core.StopCollection,'amended_completion_limit_exhausted'):self.new(client).one(self.row)
        self.assertFalse((self.work/'items/synthetic_case.json').exists())
        with self.assertRaisesRegex(core.StopCollection,'amended_completion_limit_exhausted'):self.new(Client([])).one(self.row)

    def test_nonlimit_original_failure_is_not_eligible(self):
        self.original_exhausted()
        ledger=json.loads((self.work/'budget_ledger.json').read_text())['requests']
        token=next(k for k,r in ledger.items() if r['attempt']=='1:0')
        p=self.work/'attempts'/f'{token}.json';a=json.loads(p.read_text());a['response']['incomplete_details']['reason']='other';core.save(p,a)
        client=Client([response()])
        with self.assertRaisesRegex(core.StopCollection,'not_token_limit_eligible'):self.new(client).one(self.row)
        self.assertEqual(client.state['calls'],[])

    def test_extra_attempt_or_receipt_tamper_fails(self):
        self.original_exhausted()
        ledger=json.loads((self.work/'budget_ledger.json').read_text())['requests']
        token=next(k for k,r in ledger.items() if r['attempt']=='1:0')
        p=self.work/'attempts'/f'{token}.json';a=json.loads(p.read_text());a['case_id']='other';core.save(p,a)
        with self.assertRaisesRegex(core.StopCollection,'lineage_mismatch'):self.new(Client([])).one(self.row)

    def test_third_tier_transport_retry_reserves_unknown_full_charge(self):
        self.original_exhausted();error=RuntimeError('private');error.status_code=500
        client=Client([error,response(number=3)])
        with patch.object(resume.time,'sleep'):
            collector=self.new(client);saved=collector.one(self.row)
        rows=collector.budget.state['requests'].values()
        unknown=[r for r in rows if r['status']=='unknown_usage']
        self.assertEqual(len(unknown),1);self.assertEqual(unknown[0]['charged_upper_nanodollars'],unknown[0]['reserved_nanodollars'])
        self.assertEqual([r['payload']['max_output_tokens'] for r in client.state['calls']],[32768,32768])
        self.assertEqual(saved['completion_retry'],2)

    def test_permanent_error_has_no_retry(self):
        self.original_exhausted();error=RuntimeError('private');error.status_code=401
        client=Client([error,response(number=3)])
        with self.assertRaisesRegex(core.StopCollection,'api_access_billing'):self.new(client).one(self.row)
        self.assertEqual(len(client.state['calls']),1)

    def test_low_remaining_budget_prevents_additional_dispatch(self):
        self.original_exhausted();client=Client([response(number=3)]);collector=self.new(client)
        collector.budget.cap=collector.budget.spent()+1
        with self.assertRaisesRegex(core.StopCollection,'budget_cap_before_dispatch'):collector.one(self.row)
        self.assertEqual(client.state['calls'],[])

    def test_unfinished_unknown_transport_requires_review(self):
        collector=self.new(Client([]));token=collector.budget.reserve(100,4096,self.row['transport_id'],'0:0')
        collector.budget.unknown(token,'transport_or_http_failure')
        core.save(self.work/'errors'/f'{token}.json',{'status_code':500,'error_code':None})
        with self.assertRaisesRegex(core.StopCollection,'unfinished_ambiguous'):collector.one(self.row)

    def amendment_fixture(self):
        self.identity={'protocol_sha256':'synthetic_protocol','prompt_sha256':'synthetic_prompt','source_sha256':'synthetic_source',
            'input_sha256':'synthetic_input','mapping_sha256':'synthetic_mapping','model_config':{'model':core.MODEL}}
        complete=dict(self.row,transport_id='already_complete')
        synthetics=[dict(self.row,transport_id='synthetic_correct'),dict(self.row,transport_id='synthetic_incorrect')]
        client=Client([response(number=1),response(number=2),response(number=3),response('incomplete',4096,4),response('incomplete',8192,5)])
        collector=core.Collector(client,[complete,self.row],'prompt',self.identity)
        core.save(self.work/'identity.json',{'identity':self.identity,'identity_sha256':core.jhash(self.identity),'frozen_utc':core.now()})
        for r in [complete,*synthetics]:collector.one(r)
        with self.assertRaises(core.StopCollection):collector.one(self.row)
        pilot={'status':'passed','n':28}
        core.save(self.work/'pilot.json',pilot);core.save(self.work/'pre_completion_amendment_pilot.json',pilot)
        ledger=json.loads((self.work/'budget_ledger.json').read_text());core.save(self.work/'pre_completion_amendment_budget_ledger.json',ledger)
        amendment={'additional_max_output_tokens':32768,'completion_attempts_per_case':3,'transport_attempts_per_generation':2,
            'total_usage_cap_usd':95,'additional_request_timeout_seconds':900,'scientific_analysis_protocol_changed':False,
            'parent_identity_sha256':core.jhash(self.identity),'original_protocol_sha256':self.identity['protocol_sha256'],
            'original_prompt_sha256':self.identity['prompt_sha256'],'original_collector_source_sha256':self.identity['source_sha256'],
            'research_cases_complete_at_amendment':1,'technical_synthetic_cases_complete_at_amendment':2,
            'double_exhausted_cases_at_amendment':1,'conservative_usage_upper_usd_at_amendment':collector.budget.summary()['usage_cost_upper_usd']}
        path=self.work/'amendment.json';core.save(path,amendment)
        snapshot={'parent_identity_sha256':core.jhash(self.identity),'amendment_sha256':core.sha(path),
            'ledger_sha256':core.sha(self.work/'pre_completion_amendment_budget_ledger.json'),
            'items_sha256':{p.name:core.sha(p) for p in (self.work/'items').glob('*.json')}}
        core.save(self.work/'pre_completion_amendment_snapshot.json',snapshot)
        return path,[complete,self.row]

    def test_prepare_binds_exact_filename_snapshot_and_is_idempotent(self):
        path,records=self.amendment_fixture()
        with patch.object(resume,'AMENDMENT_PATH',path):
            a,first=resume.prepare_amendment(records,self.identity)
            before=(self.work/'completion_amendment_identity.json').read_bytes()
            _,second=resume.prepare_amendment(records,self.identity)
        self.assertEqual(first,second);self.assertEqual(before,(self.work/'completion_amendment_identity.json').read_bytes())
        self.assertEqual(first['identity']['amendment_sha256'],core.sha(path))
        self.assertEqual(first['identity_sha256'],core.jhash(first['identity']))

    def test_prepare_rejects_changed_completed_score_before_binding(self):
        path,records=self.amendment_fixture()
        p=self.work/'items/already_complete.json';p.write_text(p.read_text()+'\n')
        with patch.object(resume,'AMENDMENT_PATH',path):
            with self.assertRaisesRegex(core.StopCollection,'completed_pre_amendment_score_changed'):
                resume.prepare_amendment(records,self.identity)
        self.assertFalse((self.work/'completion_amendment_identity.json').exists())

    def test_prepare_rejects_post_snapshot_unbound_request(self):
        path,records=self.amendment_fixture()
        ledger=json.loads((self.work/'budget_ledger.json').read_text());ledger['requests']['new']={'status':'metered'}
        core.save(self.work/'budget_ledger.json',ledger)
        with patch.object(resume,'AMENDMENT_PATH',path):
            with self.assertRaisesRegex(core.StopCollection,'unbound_post_snapshot_request'):
                resume.prepare_amendment(records,self.identity)

    def test_unsafe_snapshot_filename_rejected(self):
        with self.assertRaisesRegex(core.StopCollection,'unsafe_pre_amendment_snapshot_filename'):
            resume.snapshot_items({'items_sha256':{'../other.json':'digest'}})

    def test_final_manifest_separates_cases_from_generation_retries(self):
        path,records=self.amendment_fixture()
        original_item=(self.work/'items/already_complete.json').read_bytes()
        with patch.object(resume,'AMENDMENT_PATH',path):a,ar=resume.prepare_amendment(records,self.identity)
        client=Client([response(number=6)])
        collector=resume.CompletionCollector(client,records,'prompt',self.identity,a,ar)
        for r in records:collector.one(r)
        manifest=collector.finalize()
        self.assertEqual(manifest['n'],2)
        self.assertEqual(manifest['failures_and_retries']['completion_retry_cases'],1)
        self.assertEqual(manifest['failures_and_retries']['completion_retry_generation_attempts'],2)
        self.assertEqual(manifest['completion_amendment']['amended_case_count'],1)
        self.assertEqual(manifest['completion_amendment']['preserved_pre_amendment_items'],3)
        self.assertEqual(manifest['identity_sha256'],core.jhash(self.identity))
        self.assertEqual(manifest['model_config'],self.identity['model_config'])
        self.assertEqual((self.work/'items/already_complete.json').read_bytes(),original_item)
        self.assertEqual(len(client.state['calls']),1)


if __name__=='__main__':unittest.main()
