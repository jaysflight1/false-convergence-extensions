"""Bounded, resumable temporal reproduction, fair selection, and full cross-fitting."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
import warnings
from pathlib import Path
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits
from .recover import ROOT, WORK, SOURCE, digest
from .archived import temporal as old, nested
from .splits import nested_splits, grouped

OUT = ROOT / "experiments/iclr_2027_cpu_revision"
SEED = 20260824
LAYERS = tuple(range(60))
C = .01


def save(path, value):
    old.atomic_write_json(Path(path), value)


def get_rows():
    return json.loads((WORK / "private/temporal_rows.json").read_text())


def get_data():
    rows = get_rows()
    y = np.array([r["label"] for r in rows], dtype=np.int8)
    groups = np.array([r["question_id"] for r in rows])
    return rows, y, groups, nested_splits(y, groups)


class Layers:
    def __init__(self, rows, kind):
        self.rows = rows
        self.kind = kind

    def layer(self, layer):
        x = np.empty((len(self.rows), 5376), dtype=np.float32)
        for i, row in enumerate(self.rows):
            array = np.load(SOURCE / row[self.kind + "_path"], mmap_mode="r", allow_pickle=False)
            if array.shape != (60, 5376) or array.dtype != np.float16:
                raise ValueError("Original activation shape/dtype mismatch")
            x[i] = array[layer]
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite activation")
        return x

    def __getitem__(self, item):
        # Adapter for the archived evaluator without loading its 1.7 GiB cube.
        rows, layer, columns = item
        return self.layer(layer)[rows, columns]


def model(seed=SEED):
    return old.activation_model(seed, C)


def fit_scores(x, y, train, test, seed=SEED, normalize=False):
    clf = model(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        clf.fit(x[train], y[train])
    scores = clf.decision_function(x[test])
    if normalize:
        center, scale = old.z_parameters(clf.decision_function(x[train]))
        scores = (scores - center) / scale
    return scores


def score_candidate(x, y, splits, layer):
    metrics = []
    for fold, split in enumerate(splits):
        bas, aucs = [], []
        for inner, (train, valid) in enumerate(split["inner_splits"]):
            scores = fit_scores(x, y, train, valid, SEED + 100*fold + inner)
            bas.append(float(balanced_accuracy_score(y[valid], scores > 0)))
            aucs.append(float(roc_auc_score(y[valid], scores)))
        metrics.append({"layer": layer, "mean_balanced_accuracy": float(np.mean(bas)), "mean_auroc": float(np.mean(aucs)),
                        "inner_balanced_accuracy": bas, "inner_auroc": aucs})
    return metrics


def select(kind, rows, y, splits, name):
    cache = WORK / f"private/selection_{name}.json"
    signature = nested.sha256_json({"kind": kind, "splits": splits, "layers": LAYERS, "C": C, "seed": SEED,
                                    "cohort": [[r["run_id"], r["label"], r["question_id"]] for r in rows],
                                    "input_receipt_sha256": digest(WORK / "private/activation_receipts.json"),
                                    "numpy": np.__version__, "sklearn":old.package_version("scikit-learn")})
    state = json.loads(cache.read_text()) if cache.exists() else {"signature": signature, "layers": {}}
    if state["signature"] != signature:
        raise RuntimeError("Resumed selection configuration mismatch")
    arrays = Layers(rows, kind)
    for layer in LAYERS:
        if str(layer) in state["layers"]:
            continue
        started = time.monotonic()
        x = arrays.layer(layer)
        state["layers"][str(layer)] = score_candidate(x, y, splits, layer)
        save(cache, state)
        print(json.dumps({"phase": "selection", "name": name, "layer_complete": layer,
                          "seconds": round(time.monotonic()-started, 3)}), flush=True)
        del x
    tables = [[state["layers"][str(layer)][fold] for layer in LAYERS] for fold in range(len(splits))]
    selected = [max(table, key=lambda r:(r["mean_balanced_accuracy"],r["mean_auroc"],-r["layer"]))["layer"] for table in tables]
    return selected, tables


def validate_inputs():
    expected = json.loads((WORK / "private/temporal_git_blobs.json").read_text())
    receipts = []
    for relative, sha1 in expected.items():
        p = SOURCE / relative
        data = p.read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if actual != sha1:
            raise RuntimeError("Activation Git blob identity mismatch")
        array = np.load(p, allow_pickle=False)
        if array.shape != (60,5376) or array.dtype != np.float16 or not np.isfinite(array).all():
            raise RuntimeError("Invalid original activation")
        receipts.append({"path": relative, "git_blob_sha1": actual, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    save(WORK / "private/activation_receipts.json", {"files": receipts})
    save(OUT / "activation_validation.json", {"file_count": len(receipts), "payload_bytes": sum(r["bytes"] for r in receipts),
         "receipt_sha256": digest(WORK / "private/activation_receipts.json"), "all_shapes": [60,5376], "dtype": "float16", "all_finite": True})
    print(json.dumps({"phase": "validation_complete", "files": len(receipts)}), flush=True)


def manifest(rows):
    return old.TemporalManifest(rows=[old.TemporalRow(run_id=r["run_id"],question_id=r["question_id"],label=r["label"],
        outcome=r["outcome"],final_round=r["final_round"],round0_path=SOURCE/r["initial_path"],
        terminal_path=SOURCE/r["terminal_path"],metadata=r["metadata"]) for r in rows], audit={}, n_layers=60,hidden_dim=5376)


def reproduce(rows, y, splits):
    selected, tables = select("terminal", rows, y, splits, "terminal_outer")
    reference = json.loads((ROOT / "results/iab_2026/gemma/fully_nested_round0_terminal/summary.json").read_text())
    initial = Layers(rows,"initial")
    r0 = {layer: initial.layer(layer) for layer in set(selected)}
    result, outputs = old.evaluate_selected_layers(manifest(rows), Layers(rows,"terminal"), r0, selected, tables, splits, C, 1., 2000, SEED)
    np.savez_compressed(WORK / "private/archived_reproduction_oof.npz", **outputs, y=y)
    selection_error = max(abs(a[metric]-b[metric]) for ta,tb in zip(tables,reference["layer_selection"]["inner_aggregate_tables_by_outer_fold"],strict=True)
                          for a,b in zip(ta,tb,strict=True) for metric in ["mean_balanced_accuracy","mean_auroc"])
    metrics = ["round0_macro_mean_fold_auroc","terminal_macro_mean_fold_auroc","metadata_plus_round0_macro_mean_fold_auroc","metadata_plus_round0_plus_terminal_macro_mean_fold_auroc"]
    differences = {key: result[key]-reference["results"][key] for key in metrics}
    passed = selected == reference["layer_selection"]["selected_layers"] and selection_error < .002 and max(abs(v) for v in differences.values()) < .002
    save(OUT / "temporal_reproduction.json", {"status": "passed" if passed else "requires_investigation", "selected_layers": selected,
         "max_inner_aggregate_absolute_difference": selection_error,"metric_differences_from_archive": differences,"results": result,
         "tolerance": .002,"scope": "Numerical compatibility, not bitwise-identical libraries. All 60-layer selection tables checked."})
    if not passed:
        raise RuntimeError("Archived temporal reproduction failed; revised inference is blocked")
    return selected


def metrics(y, outputs, fold_ids, left, right, seed):
    return {"macro_mean_fold_auroc": {key: float(np.mean([roc_auc_score(y[fold_ids==fold], scores[fold_ids==fold]) for fold in range(5)]))
                                      for key,scores in outputs.items()},
            "fold_aurocs": {key: [float(roc_auc_score(y[fold_ids==fold],scores[fold_ids==fold])) for fold in range(5)] for key,scores in outputs.items()},
            "paired_difference": old.paired_fold_bootstrap(y,outputs[left],outputs[right],fold_ids,2000,seed),
            "uncertainty_scope": "Question bootstrap within fixed fitted outer folds; excludes training/selection uncertainty."}


def fair(rows,y,groups,splits):
    selected = {}
    for kind in ["terminal","initial"]:
        selected[kind], _ = select(kind,rows,y,splits,kind+"_outer")
    scores = {kind:np.full(len(y),np.nan) for kind in selected}
    fold_ids = np.full(len(y),-1)
    for f, split in enumerate(splits):
        tr,te = split["train_idx"],split["test_idx"]
        for kind in selected:
            scores[kind][te] = fit_scores(Layers(rows,kind).layer(selected[kind][f]),y,tr,te,SEED+f)
        fold_ids[te] = f
    np.savez_compressed(WORK / "private/fair_temporal_oof.npz", **scores, y=y, fold_ids=fold_ids, groups=groups)
    save(OUT / "fair_temporal.json", {"status":"complete","selected_layers":selected,"n":len(y),"n_tc":int(y.sum()),
         "results":metrics(y,scores,fold_ids,"terminal","initial",SEED+50000)})


def auc_selection_sensitivity(rows,y,groups,splits):
    selected={}
    for kind in ['terminal','initial']:
        state=json.loads((WORK/f'private/selection_{kind}_outer.json').read_text())
        if set(state['layers'])!={str(i) for i in LAYERS}:raise RuntimeError('Incomplete archived inner search')
        tables=[[state['layers'][str(layer)][fold] for layer in LAYERS] for fold in range(5)]
        selected[kind]=[max(table,key=lambda r:(r['mean_auroc'],r['mean_balanced_accuracy'],-r['layer']))['layer'] for table in tables]
    scores={kind:np.full(len(y),np.nan) for kind in selected};fold_ids=np.full(len(y),-1)
    for fold,split in enumerate(splits):
        train,test=split['train_idx'],split['test_idx']
        for kind in selected:
            scores[kind][test]=fit_scores(Layers(rows,kind).layer(selected[kind][fold]),y,train,test,SEED+fold)
        fold_ids[test]=fold
    np.savez_compressed(WORK/'private/auc_selected_temporal_oof.npz',**scores,y=y,fold_ids=fold_ids,groups=groups)
    save(OUT/'auc_selected_temporal_sensitivity.json',{'status':'complete','selected_layers':selected,
        'analysis_timing':'Added after observing the primary independent-selection result and its initial-fold variability; does not replace the prespecified primary.',
        'selection':'Mean inner AUROC, then balanced accuracy, then lower layer; existing inner scores only, no outer labels used.',
        'results':metrics(y,scores,fold_ids,'terminal','initial',SEED+50000)})


def stack(rows,y,groups,splits):
    if not (OUT / "fair_temporal.json").exists():
        raise RuntimeError("Fair temporal analysis must complete before stacking")
    selected = json.loads((OUT / "fair_temporal.json").read_text())["selected_layers"]
    predictions = {"metadata_plus_initial": np.full(len(y),np.nan),"metadata_plus_initial_plus_terminal":np.full(len(y),np.nan)}
    fold_ids = np.full(len(y),-1)
    selection_record = []
    for f, split in enumerate(splits):
        train,test = split["train_idx"],split["test_idx"]
        inner_scores = {kind: np.full(len(y),np.nan) for kind in selected}
        fold_selection = []
        for inner,(fit,valid) in enumerate(split["inner_splits"]):
            sub = [{"fold":0,"train_idx":fit,"test_idx":valid,"inner_splits":grouped(fit,groups,4)}]
            winners = {}
            for kind in ["terminal","initial"]:
                layers,_ = select(kind,rows,y,sub,f"stack_outer{f}_inner{inner}_{kind}")
                winners[kind] = layers[0]
                inner_scores[kind][valid] = fit_scores(Layers(rows,kind).layer(layers[0]),y,fit,valid,SEED+inner,normalize=True)
            fold_selection.append(winners)
        test_scores = {kind:fit_scores(Layers(rows,kind).layer(selected[kind][f]),y,train,test,SEED+f,normalize=True) for kind in selected}
        meta_train,meta_test,_,_ = old.fold_metadata_matrices([r["metadata"] for r in rows],train,test)
        for key,kinds in [("metadata_plus_initial",["initial"]),("metadata_plus_initial_plus_terminal",["initial","terminal"])]:
            xtr = np.column_stack([meta_train]+[inner_scores[k][train] for k in kinds])
            xte = np.column_stack([meta_test]+[test_scores[k] for k in kinds])
            if not np.isfinite(xtr).all() or not np.isfinite(xte).all():
                raise RuntimeError("Incomplete cross-fit stack")
            clf=old.metadata_model(SEED+f,1.)
            clf.fit(xtr,y[train])
            predictions[key][test]=clf.decision_function(xte)
        fold_ids[test]=f
        selection_record.append(fold_selection)
        np.savez_compressed(WORK / "private/stacking_partial_oof.npz", **predictions,y=y,fold_ids=fold_ids)
        save(WORK / "private/stacking_progress.json",{"complete_outer_folds":f+1,"selected_layers":selection_record})
        print(json.dumps({"phase":"stack_outer_complete","fold":f}),flush=True)
    np.savez_compressed(WORK / "private/strict_stacking_oof.npz", **predictions,y=y,fold_ids=fold_ids,groups=groups)
    save(OUT / "strict_stacking.json",{"status":"complete","n":len(y),"stack_selection_layers":selection_record,
         "normalization":"Each base fit uses its own training-score mean and SD for both stack-validation and outer-test predictions.",
         "results":metrics(y,predictions,fold_ids,"metadata_plus_initial_plus_terminal","metadata_plus_initial",SEED+60000)})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["validate","benchmark","reproduce","fair","auc_sensitivity","stack"])
    args=parser.parse_args()
    started=time.monotonic()
    with threadpool_limits(limits=2):
        if args.stage=="validate":
            validate_inputs()
            return
        rows,y,groups,splits=get_data()
        if args.stage=="benchmark":
            times=[]
            for layer in [0,35,59]:
                x=Layers(rows,"terminal").layer(layer)
                start=time.monotonic()
                score_candidate(x,y,[splits[0]],layer)
                times.append({"layer":layer,"four_fits_seconds":time.monotonic()-start})
            save(OUT/"temporal_timing.json",{"benchmarks":times,"threads":2})
        elif args.stage=="reproduce":reproduce(rows,y,splits)
        else:
            receipt=json.loads((OUT/"temporal_reproduction.json").read_text())
            if receipt["status"]!="passed":raise RuntimeError("Reproduction gate has not passed")
            if args.stage=="fair":fair(rows,y,groups,splits)
            elif args.stage=="auc_sensitivity":auc_selection_sensitivity(rows,y,groups,splits)
            else:stack(rows,y,groups,splits)
    print(json.dumps({"phase":args.stage+"_complete","seconds":time.monotonic()-started}),flush=True)


if __name__=="__main__":main()
