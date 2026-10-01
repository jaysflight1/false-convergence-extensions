#!/usr/bin/env python3
"""Export aggregate-compatible grade flags from explicitly trusted saved pickles.

Pickle files can execute code. This command requires an explicit trust flag and
must only be used on verified study records. It makes no network requests.
The row-level CSV is a restricted analysis input, not part of the public release.
"""
import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runs-dir',type=Path,required=True)
    ap.add_argument('--audit-jsonl',type=Path,required=True);ap.add_argument('--out-csv',type=Path,required=True)
    ap.add_argument('--consistency-out',type=Path,required=True)
    ap.add_argument('--trust-study-pickles',action='store_true');args=ap.parse_args()
    if not args.trust_study_pickles:ap.error('Only explicitly trusted study pickles may be opened')
    by_file={};rows=[]
    for f in sorted(args.runs_dir.glob('*.pkl')):
        b=f.read_bytes();rec=pickle.loads(b);by_file[f.name]=(rec,hashlib.sha256(b).hexdigest())
        initial=rec.get('baseline_correct');final=rec.get('correct');outcome=rec.get('outcome') or 'ungraded'
        assert initial is None or type(initial) is bool
        assert final is None or type(final) is bool
        assert outcome in {'TC','FC','TN','FN','ungraded'}
        rows.append({'baseline_correct':{True:'true',False:'false',None:'missing'}[initial],
                     'correct':{True:'true',False:'false',None:'missing'}[final], 'outcome':outcome})
    counts=dict.fromkeys(['records','pickle_hash_matches','audited_correct_matches','audited_outcome_matches'],0)
    seen=set()
    with args.audit_jsonl.open() as handle:
        for line in handle:
            r=json.loads(line);name=r['source']['pickle_name'];assert name not in seen;seen.add(name)
            rec,digest=by_file[name];counts['records']+=1
            counts['pickle_hash_matches']+=digest==r['source']['pickle_sha256']
            counts['audited_correct_matches']+=rec.get('correct')==r['human_audit']['final_correct']
            counts['audited_outcome_matches']+=rec.get('outcome')==r['human_audit']['final_outcome']
    args.out_csv.parent.mkdir(exist_ok=True,parents=True)
    with args.out_csv.open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=['baseline_correct','correct','outcome']);writer.writeheader();writer.writerows(rows)
    args.consistency_out.write_text(json.dumps(counts,indent=2)+'\n')
    print(json.dumps(counts))
if __name__=='__main__':main()
