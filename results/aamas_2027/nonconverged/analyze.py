"""Layer-nested correctness readouts on a protected non-converged cohort.

The input cube has shape (cases, layers, hidden dimensions). Labels are 1 for
correct and 0 for incorrect; groups are opaque exact-question identities. Raw
inputs and per-case outputs remain private. Only aggregates are public.
"""
from __future__ import annotations
import argparse, hashlib, json, time, warnings
from pathlib import Path
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

SEED=20261001

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as handle:
  for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def save(path,data):
 path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)

def grouped(indices,groups,n_splits):
 indices=np.asarray(indices,dtype=int)
 unique,inverse=np.unique(groups[indices],return_inverse=True)
 if len(unique)<n_splits:raise ValueError('Insufficient question groups')
 counts=np.bincount(inverse)
 order=np.argsort(counts,kind='stable')[::-1]
 weights=np.zeros(n_splits);allocation=np.zeros(len(unique),dtype=int)
 for group in order:
  fold=int(np.argmin(weights));weights[fold]+=counts[group];allocation[group]=fold
 row_fold=allocation[inverse]
 return [(indices[row_fold!=f],indices[row_fold==f]) for f in range(n_splits)]

def nested_splits(y,groups):
 if y.ndim!=1 or groups.shape!=y.shape or set(y)!={0,1}:raise ValueError('Invalid labels/groups')
 result=[]
 for f,(train,test) in enumerate(grouped(np.arange(len(y)),groups,5)):
  inner=grouped(train,groups,4)
  for fit,valid in [(train,test)]+inner:
   if set(groups[fit])&set(groups[valid]):raise ValueError('Question leakage')
   if len(set(y[fit]))!=2 or len(set(y[valid]))!=2:raise ValueError('A fold lacks a class')
  result.append({'fold':f,'train':train,'test':test,'inner':inner})
 return result

def choose_layer(table):
 return max(table,key=lambda row:(row['mean_balanced_accuracy'],row['mean_auroc'],-row['layer']))['layer']

def fit_predict(x,y,fit,valid,seed):
 model=LogisticRegression(C=.01,class_weight='balanced',max_iter=10000,random_state=seed,solver='lbfgs')
 with warnings.catch_warnings():
  warnings.simplefilter('error',ConvergenceWarning)
  model.fit(x[fit],y[fit])
 return model.decision_function(x[valid])

def bootstrap(y,scores,folds,groups,attempts=2000,seed=SEED+1):
 rng=np.random.default_rng(seed);draws=[];foldvalues=sorted(set(folds))
 members=[]
 for f in foldvalues:
  unique=np.unique(groups[folds==f])
  members.append([np.flatnonzero((folds==f)&(groups==group)) for group in unique])
 for _ in range(attempts):
  vals=[]
  for buckets in members:
   sample=np.concatenate([buckets[i] for i in rng.integers(0,len(buckets),len(buckets))])
   if len(set(y[sample]))<2:break
   vals.append(roc_auc_score(y[sample],scores[sample]))
  if len(vals)==len(foldvalues):draws.append(np.mean(vals))
 if not draws:raise ValueError('No valid bootstrap draws')
 return {'mean_fold_auroc_ci95':np.quantile(draws,[.025,.975]).tolist(), 'valid_draws':len(draws),
         'invalid_draws':attempts-len(draws),'attempts':attempts,'seed':seed},np.array(draws)

def main():
 p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,required=True);p.add_argument('--private-output',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--accepted-oof',type=Path);a=p.parse_args()
 a.private_output.mkdir(parents=True,exist_ok=True);a.output.mkdir(parents=True,exist_ok=True)
 with np.load(a.input_dir/'labels_groups.npz',allow_pickle=False) as d:y=d['y'];groups=d['groups']
 cube=np.load(a.input_dir/'activations.npy',mmap_mode='r',allow_pickle=False)
 if cube.shape!=(len(y),60,5376) or cube.dtype!=np.float16 or not np.isfinite(cube).all():raise ValueError('Invalid activation cube')
 if len(y)!=679 or int(y.sum())!=55:raise ValueError('Unexpected frozen cohort')
 splits=nested_splits(y,groups)
 signature=hashlib.sha256(json.dumps({'cube_sha256':digest(a.input_dir/'activations.npy'),'labels_groups_sha256':digest(a.input_dir/'labels_groups.npz'),'protocol_sha256':digest(a.output/'PROTOCOL.json'),'code_sha256':digest(__file__),'amendment_sha256':digest(a.output/'PRE_FIT_TERMINATION_AMENDMENT.json'),'numpy':np.__version__,'sklearn':sklearn.__version__},sort_keys=True).encode()).hexdigest()
 cache=a.private_output/'selection.json';state=json.loads(cache.read_text()) if cache.exists() else {'signature':signature,'layers':{}}
 if state['signature']!=signature:raise ValueError('Resume signature mismatch')
 with threadpool_limits(limits=2):
  for layer in range(60):
   if str(layer) in state['layers']:continue
   started=time.monotonic();x=np.array(cube[:,layer,:],dtype=np.float32);tables=[]
   for fold,s in enumerate(splits):
    bas=[];aucs=[]
    for j,(fit,valid) in enumerate(s['inner']):
     scores=fit_predict(x,y,fit,valid,SEED+100*fold+j)
     bas.append(float(balanced_accuracy_score(y[valid],scores>0)));aucs.append(float(roc_auc_score(y[valid],scores)))
    tables.append({'layer':layer,'mean_balanced_accuracy':float(np.mean(bas)),'mean_auroc':float(np.mean(aucs))})
   state['layers'][str(layer)]=tables;save(cache,state)
   print(json.dumps({'phase':'selection','layer':layer,'seconds':round(time.monotonic()-started,3)}),flush=True)
  selected=[choose_layer([state['layers'][str(layer)][f] for layer in range(60)]) for f in range(5)]
  scores=np.full(len(y),np.nan);foldids=np.full(len(y),-1)
  for f,s in enumerate(splits):
   scores[s['test']]=fit_predict(np.array(cube[:,selected[f],:],dtype=np.float32),y,s['train'],s['test'],SEED+f)
   foldids[s['test']]=f
 if not np.isfinite(scores).all() or np.any(foldids<0):raise ValueError('Incomplete outer evaluation')
 np.savez(a.private_output/'oof_predictions.npz',scores=scores,y=y,folds=foldids,groups=groups)
 foldresults=[]
 for f in range(5):
  idx=foldids==f
  foldresults.append({'fold':f,'n':int(idx.sum()),'correct':int(y[idx].sum()),'selected_layer':selected[f],
   'auroc':float(roc_auc_score(y[idx],scores[idx])),'balanced_accuracy':float(balanced_accuracy_score(y[idx],scores[idx]>0))})
 ci,draws=bootstrap(y,scores,foldids,groups);np.save(a.private_output/'bootstrap.npy',draws)
 result={'status':'complete','n':len(y),'correct':int(y.sum()),'incorrect':int(len(y)-y.sum()),
  'mean_fold_auroc':float(np.mean([x['auroc'] for x in foldresults])),'sd_fold_auroc':float(np.std([x['auroc'] for x in foldresults],ddof=1)),
  'mean_fold_balanced_accuracy':float(np.mean([x['balanced_accuracy'] for x in foldresults])), 'folds':foldresults,
  'bootstrap':ci,'input_signature':signature,'analysis_code_sha256':digest(__file__),
  'uncertainty_scope':'Question bootstrap within fixed outer folds; excludes training, layer-selection, grading and dataset uncertainty.',
  'interpretation_scope':'Exploratory correctness decodability within nonconverged runs; not a causal comparison or a test of convergence-specific information.',
  'versions':{'numpy':np.__version__,'sklearn':sklearn.__version__}}
 if a.accepted_oof:
  with np.load(a.accepted_oof,allow_pickle=False) as d:ay=d['y'];af=d['fold_ids'];asc=d['terminal'];ag=d['groups']
  if len(ay)!=1436 or int(ay.sum())!=190 or set(ag)&set(groups):raise ValueError('Accepted comparator census or overlap error')
  aa=[float(roc_auc_score(ay[af==f],asc[af==f])) for f in range(5)]
  result['accepted_descriptive_comparator']={'n':len(ay),'correct':int(ay.sum()),'mean_fold_auroc':float(np.mean(aa)),'fold_aurocs':aa,'oof_sha256':digest(a.accepted_oof),'caution':'Different training sizes, questions, stopping rounds and class prevalences. No hypothesis test of the difference.'}
 with np.load(a.input_dir/'termination_metadata.npz',allow_pickle=False) as d:states=d['terminal_states']
 if states.shape!=y.shape:raise ValueError('Termination metadata shape mismatch')
 for state,expected in [('MAX_ROUNDS',396),('JUDGE_PARSE_FAILED',283)]:
  include=states==state
  if int(include.sum())!=expected:raise ValueError('Terminal subgroup census mismatch')
  sfolds=[]
  for f in range(5):
   idx=include&(foldids==f)
   if len(set(y[idx]))!=2:raise ValueError('Terminal subgroup fold lacks a class')
   sfolds.append({'fold':f,'n':int(idx.sum()),'correct':int(y[idx].sum()),'auroc':float(roc_auc_score(y[idx],scores[idx]))})
  sci,sdraws=bootstrap(y[include],scores[include],foldids[include],groups[include]);np.save(a.private_output/(state.lower()+'_bootstrap.npy'),sdraws)
  result[state.lower()+'_fixed_oof_subgroup']={'n':int(include.sum()),'correct':int(y[include].sum()),'mean_fold_auroc':float(np.mean([r['auroc'] for r in sfolds])),'folds':sfolds,'bootstrap':sci,'scope':'Subgroup of fixed full-cohort OOF predictors; no subgroup-only refitting.'}
 result['terminal_state_counts']={state:int(np.sum(states==state)) for state in sorted(set(states))}
 save(a.output/'aggregate_results.json',result)
 print(json.dumps(result),flush=True)

if __name__=='__main__':main()
