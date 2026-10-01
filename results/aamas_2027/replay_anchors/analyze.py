"""Paired raw projection contrasts at a prespecified alternative replay anchor.

Input NPZ is private: baseline_x, baseline_y, replay_x, source_index,
source_key, condition, original_valid. No identifiers are written to aggregates.
Anchor/layer selection is external and must be frozen before observing outcomes.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import warnings
from pathlib import Path
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

CONDITIONS = ('answer_changed','style_only','wrong_changed_matched')

def paired(source_keys, conditions, values, valid=None):
    if valid is None: valid=np.isfinite(values)
    lookup={}
    for source,condition,value,keep in zip(source_keys,conditions,values,valid,strict=True):
        if condition not in CONDITIONS: raise ValueError('Unknown condition')
        key=(str(source),str(condition))
        if key in lookup: raise ValueError('Duplicate source-condition')
        lookup[key]=float(value) if keep and np.isfinite(value) else np.nan
    output={}
    for control in CONDITIONS[1:]:
        values_out=[]
        for source in sorted(set(map(str,source_keys))):
            a=lookup.get((source,CONDITIONS[0]),np.nan)
            b=lookup.get((source,control),np.nan)
            if np.isfinite(a) and np.isfinite(b): values_out.append(a-b)
        output[control]=np.asarray(values_out,dtype=np.float64)
    return output

def bootstrap(values,seed,n_boot=5000):
    x=np.asarray(values,dtype=np.float64)
    if len(x)==0 or not np.isfinite(x).all(): raise ValueError('No complete finite pairs')
    rng=np.random.default_rng(seed)
    draws=np.asarray([rng.choice(x,size=len(x),replace=True).mean() for _ in range(n_boot)])
    return {'n_source_pairs':len(x),'mean_raw_projection_difference':float(x.mean()),
            'ci_95':np.quantile(draws,[.025,.975]).tolist(),'bootstrap_resamples':n_boot}

def summarize(source_keys,conditions,values,valid=None):
    return {f'corrected_minus_{control}':bootstrap(x,20261001+i) for i,(control,x) in enumerate(paired(source_keys,conditions,values,valid).items())}

def run(data):
    x=np.asarray(data['baseline_x'],np.float32);y=np.asarray(data['baseline_y'],int)
    replay=np.asarray(data['replay_x'],np.float32);sources=np.asarray(data['source_index'],int)
    keys=np.asarray(data['source_key']);conditions=np.asarray(data['condition'])
    if x.ndim!=2 or replay.ndim!=2 or x.shape[1]!=replay.shape[1]: raise ValueError('Vector dimension mismatch')
    if not np.isfinite(x).all() or set(y)!={0,1}: raise ValueError('Invalid baseline')
    if len(y)!=len(x) or len(replay)!=len(sources) or np.any(sources<0) or np.any(sources>=len(x)): raise ValueError('Invalid source indices')
    if np.any(y[sources]!=0): raise ValueError('Replay source must be FC')
    paired(keys,conditions,np.zeros(len(keys))) # also validates unique pairing before fitting
    with threadpool_limits(limits=2),warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        clf=LogisticRegression(C=.01,class_weight='balanced',max_iter=2000)
        clf.fit(x,y)
    if clf.classes_.tolist()!=[0,1]:raise ValueError('Positive label mismatch')
    direction=clf.coef_[0].astype(np.float32)
    direction/=np.linalg.norm(direction)
    if not np.isfinite(direction).all() or not np.isclose(np.linalg.norm(direction),1):raise ValueError('Invalid direction')
    projections=(replay@direction).astype(float)-(x[sources]@direction).astype(float)
    valid=np.isfinite(projections)
    output={'status':'complete','coordinate':'critic final response token / stored layer 47',
       'baseline_n':len(y),'baseline_tc':int(y.sum()),'baseline_fc':int(len(y)-y.sum()),
       'assigned_sources':int(len(set(keys.tolist()))),'assigned_replays':len(keys),
       'finite_by_condition':{c:int(np.sum(valid&(conditions==c))) for c in CONDITIONS},
       'primary_all_assigned_projection_valid':summarize(keys,conditions,projections),
       'restricted_to_original_cbl_valid_mask':summarize(keys,conditions,projections,valid&data['original_valid']),
       'readout_fit_iterations':clf.n_iter_.tolist(),'direction_sha256':hashlib.sha256(direction.tobytes()).hexdigest(),
       'direction_norm':float(np.linalg.norm(direction)),
       'baseline_mean_tc_minus_fc_projection':float(np.mean(x[y==1]@direction)-np.mean(x[y==0]@direction)),
       'uncertainty':'Source-paired bootstrap conditional on this fitted baseline direction; no fitting uncertainty.',
       'scope':'Alternative-anchor fixed-L47 diagnostic, with no replay-effect-based layer or anchor search; not a causal intervention or independent replication.'}
    return output,direction,projections

def subset_baseline(data,mask):
    mask=np.asarray(mask,dtype=bool)
    if len(mask)!=len(data['baseline_y']) or not np.all(mask[data['source_index']]):raise ValueError('Common baseline excludes a replay source')
    reduced={k:np.asarray(data[k]) for k in data}
    reduced['baseline_x']=data['baseline_x'][mask];reduced['baseline_y']=data['baseline_y'][mask]
    reduced['source_index']=(np.cumsum(mask)-1)[data['source_index']]
    return reduced

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',required=True,type=Path);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--private-output',type=Path);args=ap.parse_args()
    with np.load(args.inputs,allow_pickle=False) as data:
        output,direction,projections=run(data)
        private_arrays={'direction':direction,'projections':projections}
        if 'original_baseline_eligible' in data:
            sensitivity,other_direction,other_projections=run(subset_baseline(data,data['original_baseline_eligible']))
            output['common_original_baseline_sensitivity']={key:sensitivity[key] for key in ['baseline_n','baseline_tc','baseline_fc','primary_all_assigned_projection_valid','direction_sha256']}
            output['common_original_baseline_sensitivity']['cosine_with_primary_direction']=float(direction@other_direction)
            private_arrays.update(common_baseline_direction=other_direction,common_baseline_projections=other_projections)
    output['private_input_sha256']=hashlib.sha256(args.inputs.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(output,indent=2)+'\n')
    if args.private_output:np.savez_compressed(args.private_output,**private_arrays)
    print(json.dumps({'status':'complete','baseline_n':output['baseline_n'],'assigned_sources':output['assigned_sources']}))
if __name__=='__main__':main()
