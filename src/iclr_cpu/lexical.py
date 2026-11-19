"""Reference-blind text baselines on the exact temporal cohort and folds."""
import hashlib
import json
import warnings
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from .recover import ROOT, WORK, digest
from .archived import temporal as old
from .temporal import get_data, metrics

OUT=ROOT/'experiments/iclr_2027_cpu_revision'
CANDIDATES=[(ngram,c) for ngram in [(1,1),(1,2)] for c in [.01,.1,1.,10.]]


def reference_blind_text(record):
    # A strict positive allowlist prevents accidental inclusion of gold,
    # extracted answers, audit annotations, or grader rationale.
    inputs=record['audit_inputs']
    question=str(inputs['question'])
    answer=str(inputs['terminal_proposer_response'])
    return {'question':question,'answer':answer,'combined':question+'\n'+answer}


def text_scores(text,y,train,test,ngram,c):
    vectorizer=TfidfVectorizer(ngram_range=ngram,min_df=2,max_features=20000,
                              sublinear_tf=True,strip_accents='unicode',dtype=np.float64)
    tr=vectorizer.fit_transform([text[i] for i in train])
    te=vectorizer.transform([text[i] for i in test])
    clf=LogisticRegression(C=c,class_weight='balanced',max_iter=2000,random_state=20260824)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        clf.fit(tr,y[train])
    return clf.decision_function(te)


def choose(text,y,inner):
    tables=[]
    for ngram,c in CANDIDATES:
        bas=[];aucs=[]
        for train,test in inner:
            scores=text_scores(text,y,train,test,ngram,c)
            bas.append(float(balanced_accuracy_score(y[test],scores>0)))
            aucs.append(float(roc_auc_score(y[test],scores)))
        tables.append({'ngram':ngram,'C':c,'mean_inner_balanced_accuracy':float(np.mean(bas)),
                       'mean_inner_auroc':float(np.mean(aucs))})
    winner=max(range(len(tables)),key=lambda i:(tables[i]['mean_inner_balanced_accuracy'],tables[i]['mean_inner_auroc'],-i))
    return tables[winner],tables


def length_subject_matrix(rows,text,train,test):
    subjects=sorted({rows[i]['metadata']['subject'] for i in train})
    def matrix(indices):
        return np.array([[np.log1p(len(text[i]['question'])),np.log1p(len(text[i]['answer']))]+
                         [float(rows[i]['metadata']['subject']==s) for s in subjects] for i in indices])
    tr,te=matrix(train),matrix(test);mean=tr.mean(0);sd=tr.std(0);sd[sd==0]=1
    return (tr-mean)/sd,(te-mean)/sd


def main():
    rows,y,groups,splits=get_data()
    audit_path=ROOT/'private_rebuttal_archive/gemma_grading_audit_full_evidence_20260728/restricted/full_bundle/graded_records.jsonl'
    assert digest(audit_path)=='f496e1e9f2ea721edf90246564e07c65aa732fa3ba440892adebb0fb5bcfec33'
    with audit_path.open() as f:audit={r['run_id']:r for line in f if (r:=json.loads(line))}
    text=[reference_blind_text(audit[r['run_id']]) for r in rows]
    for row,item in zip(rows,text,strict=True):
        assert row['question_id']=='text_sha256:'+hashlib.sha256(item['question'].encode()).hexdigest()
    predictions={k:np.full(len(y),np.nan) for k in ['question','answer','combined','subject_length','metadata']}
    selected=[];fold_ids=np.full(len(y),-1)
    with threadpool_limits(limits=2):
        for fold,split in enumerate(splits):
            tr,te=split['train_idx'],split['test_idx'];fold_ids[te]=fold;choices={}
            for view in ['question','answer','combined']:
                strings=[r[view] for r in text]
                winner,tables=choose(strings,y,split['inner_splits'])
                predictions[view][te]=text_scores(strings,y,tr,te,tuple(winner['ngram']),winner['C'])
                choices[view]={'selected':winner,'candidate_table':tables}
                print(json.dumps({'phase':'lexical_view_complete','fold':fold,'view':view}),flush=True)
            for view in ['subject_length','metadata']:
                if view=='subject_length':xtr,xte=length_subject_matrix(rows,text,tr,te)
                else:xtr,xte,_,_=old.fold_metadata_matrices([r['metadata'] for r in rows],tr,te)
                clf=LogisticRegression(C=1.,class_weight='balanced',max_iter=2000,random_state=20260824)
                clf.fit(xtr,y[tr]);predictions[view][te]=clf.decision_function(xte)
            selected.append(choices)
            np.savez_compressed(WORK/'private/lexical_partial_oof.npz',**predictions,y=y,fold_ids=fold_ids)
    assert all(np.isfinite(v).all() for v in predictions.values())
    hidden=np.load(WORK/'private/fair_temporal_oof.npz',allow_pickle=False)
    assert np.array_equal(hidden['fold_ids'],fold_ids) and np.array_equal(hidden['y'],y)
    predictions['terminal_hidden']=hidden['terminal']
    predictions['initial_hidden']=hidden['initial']
    summary=metrics(y,predictions,fold_ids,'terminal_hidden','combined',20260824+70000)
    np.savez_compressed(WORK/'private/lexical_oof.npz',**predictions,y=y,fold_ids=fold_ids)
    old.atomic_write_json(OUT/'lexical_baselines.json',{'status':'complete','n':len(y),'n_tc':int(y.sum()),'selected':selected,
        'feature_source':'Private audited question and terminal proposer response only. No reference answer, extracted grader answer, audit rationale, or identifiers.',
        'text_pipeline':'Train-only TF-IDF, min_df=2, max_features=20000, sublinear TF, unigram versus unigram+bigram; nested C in 0.01/0.1/1/10.',
        'paired_contrast':'Terminal hidden-state AUROC minus combined question-and-answer TF-IDF AUROC on identical held-out questions.',
        'results':summary,'scope':'A surface-text baseline; not a language-model verifier or a test of all information in text.'})
    print(json.dumps({'phase':'lexical_complete'}),flush=True)


if __name__=='__main__':main()
