import json
from pathlib import Path
import tempfile
import subprocess
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

from src.iclr_reasoning_collector import collect as c


def response(p=.7,status='completed',input_tokens=100,output_tokens=200):
    return {'id':'resp_synthetic','model':c.MODEL,'status':status,
            'incomplete_details':{'reason':'max_output_tokens'} if status=='incomplete' else None,
            'usage':{'input_tokens':input_tokens,'output_tokens':output_tokens,'output_tokens_details':{'reasoning_tokens':100}},
            'output':[{'type':'message','content':[{'type':'output_text','text':json.dumps({'probability_correct':p})}]}]}


class FakeClient:
    def __init__(self,outputs):
        self.outputs=list(outputs);self.calls=[]
        self.responses=SimpleNamespace(create=self.create,input_tokens=SimpleNamespace(count=lambda **kwargs:SimpleNamespace(input_tokens=100)))
    def create(self,**kwargs):
        self.calls.append(kwargs)
        value=self.outputs.pop(0)
        if isinstance(value,Exception):raise value
        return SimpleNamespace(model_dump=lambda mode:value)


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name)
        self.work_patch=patch.object(c,'WORK',self.path);self.work_patch.start()
        self.record={'transport_id':'synthetic_id','question':'Test question','terminal_response':'Candidate response'}
    def tearDown(self):
        self.work_patch.stop();self.temp.cleanup()

    def test_prompt_allowlist_hides_id_and_forbids_reference(self):
        payload=c.request_payload(self.record,'frozen instructions')
        self.assertNotIn('synthetic_id',json.dumps(payload))
        self.assertEqual(json.loads(payload['input'][0]['content']),{'question':'Test question','candidate_response':'Candidate response'})
        self.assertEqual(payload['tools'],[]);self.assertFalse(payload['store'])
        self.assertEqual(payload['service_tier'],'default')
        self.assertEqual(payload['truncation'],'disabled')
        with self.assertRaisesRegex(c.StopCollection,'allowlist'):
            c.request_payload(dict(self.record,reference='gold'),'p')
        with self.assertRaisesRegex(c.StopCollection,'unsafe_transport'):
            c.request_payload(dict(self.record,transport_id='../escape'),'p')

    def test_count_payload_preserves_all_model_input_fields(self):
        p=c.request_payload(self.record,'p')
        counted=c.count_payload(p)
        self.assertNotIn('max_output_tokens',counted)
        for key in ['input','instructions','model','reasoning','text','tools','truncation']:
            self.assertEqual(p[key],counted[key])

    def test_parse_valid_extremes_and_reject_invalid_probability(self):
        for p in (0,1,.123):self.assertEqual(c.parse_probability(response(p)),p)
        for p in (-.1,1.1,float('nan'),True,'0.7'):
            with self.assertRaises(c.StopCollection):c.parse_probability(response(p))

    def test_refusal_incomplete_extra_fields_and_non_json_rejected(self):
        with self.assertRaisesRegex(c.StopCollection,'not_completed'):
            c.parse_probability(response(status='incomplete'))
        r=response();r['output'][0]['content']=[{'type':'refusal','refusal':'test'}]
        with self.assertRaisesRegex(c.StopCollection,'refusal'):c.parse_probability(r)
        for text in ['not json','{"probability_correct":0.2,"reason":"extra"}']:
            r=response();r['output'][0]['content'][0]['text']=text
            with self.assertRaises(c.StopCollection):c.parse_probability(r)

    def test_atomic_budget_no_concurrent_overspend(self):
        amount=(100+1024)*c.INPUT_NANODOLLARS+4096*c.OUTPUT_NANODOLLARS
        b=c.Budget(self.path/'ledger.json',cap=amount*3)
        def call(i):
            try:return b.reserve(100,4096,str(i),'0')
            except c.StopCollection:return None
        with ThreadPoolExecutor(max_workers=8) as pool:tokens=list(pool.map(call,range(20)))
        self.assertEqual(sum(t is not None for t in tokens),3)
        self.assertEqual(b.spent(),amount*3)

    def test_workspace_lock_excludes_other_process_and_releases(self):
        path=self.path/'collection.lock'
        script="import fcntl,sys; f=open(sys.argv[1],'a+'); fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)"
        with c.WorkspaceLock(path):
            child=subprocess.run([sys.executable,'-c',script,str(path)],capture_output=True)
            self.assertNotEqual(child.returncode,0)
            with self.assertRaisesRegex(c.StopCollection,'already_locked'):
                with c.WorkspaceLock(path): pass
        child=subprocess.run([sys.executable,'-c',script,str(path)],capture_output=True)
        self.assertEqual(child.returncode,0)

    def test_case_history_uses_budget_lock(self):
        b=c.Budget(self.path/'ledger.json')
        b.reserve(100,4096,'exists','0')
        started=threading.Event()
        def lookup():
            started.set()
            return b.has_case('exists')
        with ThreadPoolExecutor(max_workers=1) as pool:
            with b.lock:
                future=pool.submit(lookup)
                self.assertTrue(started.wait(2))
                self.assertFalse(future.done())
            self.assertTrue(future.result(timeout=2))
        self.assertFalse(b.has_case('absent'))

    def test_successful_usage_and_unknown_usage_are_accounted(self):
        b=c.Budget(self.path/'ledger.json')
        t=b.reserve(100,4096,'a','0');b.settle(t,response())
        self.assertEqual(b.spent(),100*c.INPUT_NANODOLLARS+200*c.OUTPUT_NANODOLLARS)
        t=b.reserve(100,4096,'b','0');reserved=b.spent();b.unknown(t,'timeout')
        self.assertEqual(b.spent(),reserved)
        self.assertEqual(b.summary()['unknown_usage_requests'],1)
        b2=c.Budget(self.path/'ledger.json');self.assertEqual(b.spent(),b2.spent())

    def test_unresolved_inflight_and_overrun_fail_closed(self):
        b=c.Budget(self.path/'ledger.json');t=b.reserve(100,4096,'a','0')
        with self.assertRaisesRegex(c.StopCollection,'unresolved_inflight'):
            c.Budget(self.path/'ledger.json')
        with self.assertRaisesRegex(c.StopCollection,'exceeds_reserved'):
            b.settle(t,response(output_tokens=9000))

    def test_missing_usage_retains_reservation(self):
        b=c.Budget(self.path/'ledger.json');t=b.reserve(100,4096,'a','0');before=b.spent()
        r=response();del r['usage']
        with self.assertRaisesRegex(c.StopCollection,'missing_usage'):b.settle(t,r)
        self.assertEqual(before,b.spent())

    def test_failure_and_retry_attempt_counts_include_incomplete_and_unknown(self):
        b=c.Budget(self.path/'ledger.json')
        t=b.reserve(100,4096,'a','0');b.settle(t,response(status='incomplete'))
        t=b.reserve(100,8192,'a','1');b.settle(t,response())
        t=b.reserve(100,4096,'b','0');b.unknown(t,'timeout')
        t=b.reserve(100,4096,'b','1');b.settle(t,response())
        summary=b.summary()
        self.assertEqual(summary['request_attempts'],4)
        self.assertEqual(summary['failed_generation_attempts'],2)
        self.assertEqual(summary['retry_generation_attempts'],2)

    def test_pilot_deterministic_no_labels_and_longest_included(self):
        records=[dict(transport_id=f'x{i}',question='q'*(i+1),terminal_response='a') for i in range(80)]
        a=c.choose_pilot(records);b=c.choose_pilot(list(reversed(records)))
        self.assertEqual(a,b);self.assertEqual(len(a),28)
        self.assertTrue({f'x{i}' for i in range(72,80)} <= {r['transport_id'] for r in a})

    def test_key_file_formats_no_network(self):
        for text in ['sk-synthetic','OPENAI_API_KEY="sk-synthetic"','export OPENAI_API_KEY=sk-synthetic',json.dumps({'api_key':'sk-synthetic'})]:
            path=self.path/'key';path.write_text(text)
            self.assertEqual(c.read_key(path),'sk-synthetic')
        path.write_text('not a key')
        with self.assertRaisesRegex(c.StopCollection,'invalid_api_key'):c.read_key(path)

    def test_success_saved_and_resume_never_resends(self):
        client=FakeClient([response()]);collector=c.Collector(client,[],'prompt',{'id':'x'})
        first=collector.one(self.record);second=collector.one(self.record)
        self.assertEqual(first,second);self.assertEqual(len(client.calls),1)
        self.assertEqual(first['probability_correct'],.7)

    def test_incomplete_retries_once_with_only_larger_budget(self):
        client=FakeClient([response(status='incomplete'),response()]);collector=c.Collector(client,[],'prompt',{'id':'x'})
        saved=collector.one(self.record)
        self.assertEqual(saved['completion_retry'],1)
        self.assertEqual([p['max_output_tokens'] for p in client.calls],[4096,8192])
        a,b=client.calls
        self.assertEqual(c.count_payload(a),c.count_payload(b))

    def test_valid_low_probability_is_never_retried(self):
        client=FakeClient([response(0)]);collector=c.Collector(client,[],'prompt',{'id':'x'})
        saved=collector.one(self.record)
        self.assertEqual(saved['probability_correct'],0)
        self.assertEqual(len(client.calls),1)

    def test_second_incomplete_halts_instead_of_discarding_case(self):
        client=FakeClient([response(status='incomplete'),response(status='incomplete')])
        collector=c.Collector(client,[],'prompt',{'id':'x'})
        with self.assertRaises(c.StopCollection):collector.one(self.record)
        self.assertEqual(len(client.calls),2)
        self.assertFalse((self.path/'items/synthetic_id.json').exists())
        with self.assertRaisesRegex(c.StopCollection,'unfinished_prior_case'):
            collector.one(self.record)

    def test_permanent_api_error_halts_without_retry(self):
        error=RuntimeError('sensitive server message');error.status_code=401;error.code='invalid_api_key'
        client=FakeClient([error]);collector=c.Collector(client,[],'prompt',{'id':'x'})
        with self.assertRaisesRegex(c.StopCollection,'api_access_billing_or_transport_failure'):
            collector.one(self.record)
        self.assertEqual(len(client.calls),1)
        for p in self.path.rglob('*.json'):
            self.assertNotIn('sensitive server message',p.read_text())

    def test_budget_exhaustion_prevents_dispatch(self):
        client=FakeClient([response()]);collector=c.Collector(client,[],'prompt',{'id':'x'})
        collector.budget.cap=1
        with self.assertRaisesRegex(c.StopCollection,'budget_cap_before_dispatch'):
            collector.one(self.record)
        self.assertEqual(len(client.calls),0)


if __name__=='__main__':unittest.main()
