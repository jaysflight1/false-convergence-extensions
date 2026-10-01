#!/usr/bin/env python3
"""Audit saved grade transitions and rewrite controls without exporting research text.

Inputs remain restricted; the output contains aggregate counts and measurements, with no questions, answers,
row identifiers, author fields, or source paths. No inference is performed.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path


def jsonl(path):
    return [json.loads(s) for s in path.read_text().split('\n') if s.strip()]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def style_microedit(text):
    if '**Reasoning:**' in text:
        return text.replace('**Reasoning:**', 'Reasoning:', 1)
    if 'Reasoning:' in text:
        return text.replace('Reasoning:', '**Reasoning:**', 1)
    return text + '\n'


def answer_lines(text):
    # Use the recorded scaffold's ANSWER marker rule.
    return re.findall(r'(?im)^\s*ANSWER\s*:\s*(.*?)\s*$', text)


def quantile(xs, q):
    xs=sorted(xs)
    if not xs:return None
    i=(len(xs)-1)*q; a=int(i);b=min(a+1,len(xs)-1)
    return xs[a]+(xs[b]-xs[a])*(i-a)


def describe(xs):
    return {'n':len(xs),'mean':statistics.mean(xs) if xs else None,
            'median':statistics.median(xs) if xs else None,
            'p05':quantile(xs,.05),'p95':quantile(xs,.95),
            'min':min(xs) if xs else None,'max':max(xs) if xs else None}


def transition_summary(records):
    counts=collections.Counter(); missing=collections.Counter(); outcomes=collections.Counter()
    for rec in records:
        initial=rec.get('baseline_correct');terminal=rec.get('correct')
        outcomes[rec.get('outcome') or 'ungraded']+=1
        if type(initial) is bool and type(terminal) is bool:
            counts[(initial,terminal)]+=1
        elif type(initial) is not bool and type(terminal) is not bool:missing['both']+=1
        elif type(initial) is not bool:missing['initial_only']+=1
        else:missing['terminal_only']+=1
    n=sum(counts.values()); improved=counts[False,True]; worsened=counts[True,False];discord=improved+worsened
    p=min(1.,2*sum(math.comb(discord,k) for k in range(min(improved,worsened)+1))/2**discord) if discord else 1.
    return {'records':len(records),'paired_grades':n,'transition_counts':{
        'correct_to_correct':counts[True,True],'correct_to_incorrect':worsened,
        'incorrect_to_correct':improved,'incorrect_to_incorrect':counts[False,False]},
        'missing_grade_counts':dict(missing),'terminal_outcomes':dict(outcomes),
        'initial_accuracy':(counts[True,True]+worsened)/n if n else None,
        'terminal_accuracy':(counts[True,True]+improved)/n if n else None,
        'accuracy_difference':(improved-worsened)/n if n else None,
        'mcnemar_two_sided_exact_p':p}


def rewrite_summary(sources,manifests,inputs,analysis_records):
    source_by={r['run_id']:r for r in sources}
    assert len(source_by)==len(sources),'Duplicate source keys'
    manifest_by={(r['run_id'],r['condition']):r for r in manifests}
    assert len(manifest_by)==len(manifests),'Duplicate manifest condition keys'
    by_condition={};bad_hashes=0
    for condition in sorted({r['condition'] for r in manifests}):
        rows=[r for r in manifests if r['condition']==condition];metrics=collections.defaultdict(list);checks=collections.Counter()
        for r in rows:
            s=source_by[r['run_id']];old=s['original_proposer_input'];new=r['counterfactual_proposer_input']
            checks['original_hash_matches'] += sha(old)==r['original_proposer_input_sha256']
            checks['replacement_hash_matches'] += sha(new)==r['counterfactual_proposer_input_sha256']
            checks['literal_answer_lines_equal'] += answer_lines(old)==answer_lines(new)
            checks['answer_marker_count_equal'] += len(answer_lines(old))==len(answer_lines(new))
            checks['exact_scaffold_style_microedit'] += new==style_microedit(old)
            checks['nonempty_replacement'] += bool(new.strip())
            ratio=len(new)/len(old); metrics['character_length_ratio'].append(ratio)
            metrics['character_length_change'].append(len(new)-len(old))
            metrics['whitespace_word_count_ratio'].append(len(new.split())/max(1,len(old.split())))
            checks['character_ratio_within_0.9_to_1.1'] += .9<=ratio<=1.1
        by_condition[condition]={'n':len(rows),'measurements':{k:describe(v) for k,v in metrics.items()},'checks':dict(checks),
            'manifest_rewrite_source_counts':dict(collections.Counter(r.get('rewrite_source','missing') for r in rows)),
            'manifest_verification_status_counts':dict(collections.Counter(r.get('edit_audit',{}).get('verification_status','missing') for r in rows))}
    runtime_by=collections.defaultdict(list)
    for r in inputs:runtime_by[(r['source_run_id'],r['condition'])].append(r)
    matches=conflicts=unmatched=0
    for key,rows in runtime_by.items():
        if key not in manifest_by:unmatched+=1;continue
        expected=manifest_by[key]['counterfactual_proposer_input']
        if all(r['counterfactual_proposer_input']==expected for r in rows):matches+=1
        else:conflicts+=1
    # Compare coverage against recorded replay results rather than assume every
    # prepared manifest row ran merely because its verification status is pending.
    result_keys={(r['source_run_id'],r['condition']) for r in analysis_records}
    common=result_keys & set(manifest_by)
    return {'source_count':len(sources),'manifest_rows':len(manifests),
        'conditions':by_condition,
        'runtime_input_coverage':{'saved_rows':len(inputs),'unique_condition_keys':len(runtime_by),
          'duplicate_rows':len(inputs)-len(runtime_by),'exact_manifest_matches':matches,
          'conflicting_condition_keys':conflicts,'keys_not_in_manifests':unmatched},
        'replay_result_coverage':{'unique_condition_keys':len(result_keys),
          'keys_present_in_manifests':len(common),'results_missing_manifest':len(result_keys-set(manifest_by)),
          'manifest_keys_missing_results':len(set(manifest_by)-result_keys)},
        'interpretation':[
          'The manual sentinel does not establish human-only authorship.',
          'Pending manifest verification status does not prove whether a later independent semantic review took place.',
          'Observed character/marker checks do not establish equivalent style or confidence.',
          'Saved runtime input coverage and prepared manifest coverage are distinct.']}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--grade-census',type=Path,required=True)
    ap.add_argument('--private-dir',type=Path,required=True);ap.add_argument('--replay-records',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    records=[]
    for row in csv.DictReader(args.grade_census.open()):
        records.append({'baseline_correct':{'true':True,'false':False,'missing':None}[row['baseline_correct']],
                        'correct':{'true':True,'false':False,'missing':None}[row['correct']],
                        'outcome':row['outcome']})
    sources=[];manifests=[];inputs=[]
    for f in sorted(args.private_dir.glob('manifests*__sources.jsonl')):sources.extend(jsonl(f))
    for f in sorted(args.private_dir.glob('manifests*with_wrong_changed_pending.jsonl')):manifests.extend(jsonl(f))
    for f in sorted(args.private_dir.glob('fc_to_tc*_inputs.jsonl')):inputs.extend(jsonl(f))
    result={'schema_version':1,'grade_transitions':transition_summary(records),
            'rewrite_controls':rewrite_summary(sources,manifests,inputs,jsonl(args.replay_records))}
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'paired_grades':result['grade_transitions']['paired_grades'],
      'rewrite_sources':result['rewrite_controls']['source_count'],
      'runtime_coverage':result['rewrite_controls']['runtime_input_coverage']}))
if __name__=='__main__':main()
