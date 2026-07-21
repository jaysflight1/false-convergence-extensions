"""Pre-registered TC-vs-FC linear probe protocol on residual-stream
activations, plus the full Stage-1 + Stage-3 specificity battery.

Per anchor:
  - Nested GroupKFold (group = question_id) with held-out layer selection per
    outer fold. Confirmatory metric is held-out bal-acc / AUROC at the
    fold-picked layer.
  - Exploratory: argmax of the held-out per-layer mean curve (test-selected,
    so fixed-layer numbers there are exploratory).
  - Downstream battery at the exploratory cell: shuffle baseline, +/-2-layer
    specificity sweep, orthogonal-complement re-probe, random-direction null,
    held-out margin residualization vs judge logit margin, metadata baselines,
    within-round breakdowns, question-level bootstrap CIs.
  - Saves the chosen direction `d` as probe_direction.npz for downstream
    counterfactual replays.

Inputs:  --runs_dir / --acts_dir (globbed; re-runs with new data require no
code changes).
Outputs: probe_tc_vs_fc_summary.json (keys: confirmatory_per_anchor,
exploratory_per_anchor, downstream_evaluation), probe_direction.npz, plots.

Also preserves three legacy probes for backward compatibility:
TN-vs-FN, correct-vs-incorrect (final round), correct-vs-incorrect (round 0).
"""
import argparse, json, pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from joblib import Parallel, delayed

# Worker count for joblib.Parallel layer-loop dispatch. Set from main().
_N_JOBS = 1

ANCHOR_SPECS = [
    ("proposer", "#2196F3"),
    ("critic", "#E53935"),
    ("critic_prompt_end", "#F4511E"),
    ("critic_blockers_label", "#6D4C41"),
    ("critic_issues", "#8E24AA"),
    ("critic_first_issue", "#5E35B1"),
    ("judge", "#43A047"),
    ("judge_prompt_end", "#FB8C00"),
    ("judge_decision_label", "#00897B"),
    ("judge_decision", "#00ACC1"),
]

# Anchors used for the pre-registered TC-vs-FC sweep (must exist on disk).
PRIMARY_ANCHORS = [
    "proposer", "critic", "critic_blockers_label",
    "judge", "judge_decision_label",
]


# =============================================================================
# Data loaders
# =============================================================================

def _safe_load_pkl(pkl):
    """Return the pickled record or None if the file isn't a real pickle
    (e.g. an unpulled git-LFS pointer)."""
    try:
        with open(pkl, "rb") as f:
            return pickle.load(f)
    except (pickle.UnpicklingError, EOFError):
        return None


def _question_id(rec):
    """Group key for GroupKFold. Falls back to run_id if no question_id."""
    q = rec.get("question") or {}
    if isinstance(q, dict):
        for k in ("id", "question_id", "qid"):
            if q.get(k):
                return str(q[k])
    return str(rec.get("run_id"))


def load_data(runs_dir: Path, acts_dir: Path, anchor: str, outcome_filter: tuple):
    X, y, groups = [], [], []
    for pkl in sorted(runs_dir.glob("*.pkl")):
        rec = _safe_load_pkl(pkl)
        if rec is None: continue
        outcome = rec.get("outcome")
        if outcome not in outcome_filter:
            continue
        final_r = len(rec["rounds"]) - 1
        act_path = acts_dir / f"{rec['run_id']}_r{final_r}_{anchor}.npy"
        if not act_path.exists():
            continue
        X.append(np.load(act_path).astype(np.float32))
        y.append(1 if outcome == outcome_filter[0] else 0)
        groups.append(_question_id(rec))
    if not X:
        return None, None, None
    return np.stack(X), np.array(y), np.array(groups)


def load_data_with_margin(runs_dir: Path, acts_dir: Path, anchor: str,
                          outcome_filter: tuple):
    """Like load_data, plus per-run terminal-round judge_margin (or None)."""
    X, y, groups, margins, run_ids = [], [], [], [], []
    for pkl in sorted(runs_dir.glob("*.pkl")):
        rec = _safe_load_pkl(pkl)
        if rec is None: continue
        outcome = rec.get("outcome")
        if outcome not in outcome_filter:
            continue
        final_r = len(rec["rounds"]) - 1
        act_path = acts_dir / f"{rec['run_id']}_r{final_r}_{anchor}.npy"
        if not act_path.exists():
            continue
        rr = rec["rounds"][final_r]
        X.append(np.load(act_path).astype(np.float32))
        y.append(1 if outcome == outcome_filter[0] else 0)
        groups.append(_question_id(rec))
        margins.append(rr.get("judge_margin"))
        run_ids.append(rec["run_id"])
    if not X:
        return None, None, None, None, None
    return (np.stack(X), np.array(y), np.array(groups),
            np.array(margins, dtype=object), np.array(run_ids))


# Metadata feature names (numeric block; subject is one-hot encoded separately).
META_NUMERIC = [
    "terminal_round", "p_seq_len", "c_seq_len", "j_seq_len",
    "judge_margin", "n_critic_issues", "answer_length",
]


def _extract_meta_row(rec):
    """Pull the metadata-baseline features for one record (terminal round)."""
    final_r = len(rec["rounds"]) - 1
    rr = rec["rounds"][final_r]
    issues = rr.get("critic_issues") or []
    final_text = rec.get("proposer_final_text") or rr.get("proposer") or ""
    return {
        "subject": rec.get("subject") or "unknown",
        "terminal_round": float(final_r),
        "p_seq_len": float(rr.get("p_seq_len") or 0),
        "c_seq_len": float(rr.get("c_seq_len") or 0),
        "j_seq_len": float(rr.get("j_seq_len") or 0),
        "judge_margin": rr.get("judge_margin"),
        "n_critic_issues": float(len(issues)),
        "answer_length": float(len(final_text)),
    }


def load_data_with_meta(runs_dir: Path, acts_dir: Path, anchor: str,
                        outcome_filter: tuple):
    """Like load_data_with_margin, plus the full metadata-baseline feature
    set. Returns (X, y, groups, margins, run_ids, meta_rows, terminal_rounds).
    `meta_rows` is a list of per-run dicts (post-encoding happens upstream so
    the subject vocabulary can be shared across baselines).
    """
    X, y, groups, margins, run_ids, meta_rows, terminal_rounds = (
        [], [], [], [], [], [], []
    )
    for pkl in sorted(runs_dir.glob("*.pkl")):
        rec = _safe_load_pkl(pkl)
        if rec is None: continue
        outcome = rec.get("outcome")
        if outcome not in outcome_filter:
            continue
        final_r = len(rec["rounds"]) - 1
        act_path = acts_dir / f"{rec['run_id']}_r{final_r}_{anchor}.npy"
        if not act_path.exists():
            continue
        rr = rec["rounds"][final_r]
        X.append(np.load(act_path).astype(np.float32))
        y.append(1 if outcome == outcome_filter[0] else 0)
        groups.append(_question_id(rec))
        margins.append(rr.get("judge_margin"))
        run_ids.append(rec["run_id"])
        meta_rows.append(_extract_meta_row(rec))
        terminal_rounds.append(final_r)
    if not X:
        return (None,) * 7
    return (np.stack(X), np.array(y), np.array(groups),
            np.array(margins, dtype=object), np.array(run_ids),
            meta_rows, np.array(terminal_rounds))


def encode_metadata(meta_rows):
    """One-hot the subject vocabulary, mean-impute judge_margin, return
    (M, feature_names). Imputation happens here because LR can't take NaN."""
    subjects = sorted({r["subject"] for r in meta_rows})
    margins = [r["judge_margin"] for r in meta_rows
               if r["judge_margin"] is not None]
    margin_fill = float(np.mean(margins)) if margins else 0.0

    cols, names = [], []
    for k in META_NUMERIC:
        if k == "judge_margin":
            cols.append([(r[k] if r[k] is not None else margin_fill)
                         for r in meta_rows])
        else:
            cols.append([r[k] for r in meta_rows])
        names.append(k)
    for s in subjects:
        cols.append([1.0 if r["subject"] == s else 0.0 for r in meta_rows])
        names.append(f"subject={s}")
    M = np.array(cols, dtype=np.float32).T  # [n, n_features]
    return M, names


def load_data_by_correctness(runs_dir: Path, acts_dir: Path, anchor: str):
    X, y, groups = [], [], []
    for pkl in sorted(runs_dir.glob("*.pkl")):
        rec = _safe_load_pkl(pkl)
        if rec is None: continue
        if rec.get("correct") is None:
            continue
        final_r = len(rec["rounds"]) - 1
        act_path = acts_dir / f"{rec['run_id']}_r{final_r}_{anchor}.npy"
        if not act_path.exists():
            continue
        X.append(np.load(act_path).astype(np.float32))
        y.append(1 if rec["correct"] else 0)
        groups.append(_question_id(rec))
    if not X:
        return None, None, None
    return np.stack(X), np.array(y), np.array(groups)


def load_data_round0(runs_dir: Path, acts_dir: Path, anchor: str):
    X, y, groups = [], [], []
    for pkl in sorted(runs_dir.glob("*.pkl")):
        rec = _safe_load_pkl(pkl)
        if rec is None: continue
        if rec.get("correct") is None:
            continue
        act_path = acts_dir / f"{rec['run_id']}_r0_{anchor}.npy"
        if not act_path.exists():
            continue
        X.append(np.load(act_path).astype(np.float32))
        y.append(1 if rec["correct"] else 0)
        groups.append(_question_id(rec))
    if not X:
        return None, None, None
    return np.stack(X), np.array(y), np.array(groups)


# =============================================================================
# Legacy probe (used by Comparisons 1-3)
# =============================================================================

def probe_layer(X_layer, y, groups, shuffle=False, n_splits=5, seed=0):
    rng = np.random.default_rng(seed)
    y_use = rng.permutation(y) if shuffle else y

    n_unique_groups = len(np.unique(groups))
    if n_unique_groups >= n_splits:
        n_splits = min(n_splits, n_unique_groups)
        cv = GroupKFold(n_splits=n_splits)
        splits = cv.split(X_layer, y_use, groups)
    else:
        min_class = min(np.bincount(y_use))
        n_splits = min(n_splits, min_class)
        if n_splits < 2:
            return 0.5, 0.5, 0.5
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = cv.split(X_layer, y_use)

    accs, bal_accs, aucs = [], [], []
    for tr, te in splits:
        if len(np.unique(y_use[tr])) < 2 or len(np.unique(y_use[te])) < 2:
            continue
        clf = LogisticRegression(max_iter=2000, C=0.01, class_weight="balanced")
        clf.fit(X_layer[tr], y_use[tr])
        y_pred = clf.predict(X_layer[te])
        y_score = clf.decision_function(X_layer[te])
        accs.append(float((y_pred == y_use[te]).mean()))
        bal_accs.append(balanced_accuracy_score(y_use[te], y_pred))
        aucs.append(roc_auc_score(y_use[te], y_score))
    if not accs:
        return 0.5, 0.5, 0.5
    return float(np.mean(accs)), float(np.mean(bal_accs)), float(np.mean(aucs))


def run_comparison(label, pos_label, neg_label, anchors_data, save_path):
    fig, ax = plt.subplots(figsize=(10, 5))
    has_data = False
    for anchor, color in ANCHOR_SPECS:
        if anchor not in anchors_data or anchors_data[anchor][0] is None:
            continue
        X_a, y_a, g_a = anchors_data[anchor]
        n_pos = int(y_a.sum())
        n_neg = len(y_a) - n_pos
        print(f"  {anchor}: {len(y_a)} runs, {pos_label}={n_pos}, {neg_label}={n_neg}")
        if n_pos < 3 or n_neg < 3:
            print(f"    Skipping -- insufficient examples")
            continue
        n_layers = X_a.shape[1]
        true_stats = Parallel(n_jobs=_N_JOBS)(
            delayed(probe_layer)(X_a[:, L], y_a, g_a, shuffle=False)
            for L in range(n_layers)
        )
        shuf_stats = Parallel(n_jobs=_N_JOBS)(
            delayed(probe_layer)(X_a[:, L], y_a, g_a, shuffle=True)
            for L in range(n_layers)
        )
        true_bal = [s[1] for s in true_stats]
        true_auc = [s[2] for s in true_stats]
        shuf_bal = [s[1] for s in shuf_stats]
        shuf_auc = [s[2] for s in shuf_stats]
        ax.plot(true_bal, label=f"{anchor} (true)", color=color, lw=2)
        ax.plot(shuf_bal, label=f"{anchor} (shuffled)", color=color, ls="--", alpha=0.5, lw=1.5)
        sel = [tb - sb for tb, sb in zip(true_bal, shuf_bal)]
        best_L = int(np.argmax(sel))
        print(f"    Best layer (by bal-acc sel): L{best_L}  "
              f"bal_acc={true_bal[best_L]:.3f} shuf={shuf_bal[best_L]:.3f} "
              f"sel={sel[best_L]:+.3f}  |  auc={true_auc[best_L]:.3f}")
        for L in list(range(0, n_layers, 8)) + [n_layers - 1]:
            print(f"    L{L:2d}: bal={true_bal[L]:.3f} shuf={shuf_bal[L]:.3f} "
                  f"auc={true_auc[L]:.3f} shuf_auc={shuf_auc[L]:.3f}")
        has_data = True
    if has_data:
        ax.axhline(0.5, color="gray", ls=":", alpha=0.5, label="chance")
        ax.set_xlabel("Layer"); ax.set_ylabel("Balanced accuracy")
        ax.set_title(label); ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(save_path, dpi=150)
        print(f"  Saved {save_path}")
    else:
        print(f"  No data for {label} -- skipping plot")
    plt.close()


# =============================================================================
# Pre-registered Stage-1 + Stage-3 protocol (TC vs FC)
# =============================================================================

def _fit_eval_layer(X_layer, y, train_idx, test_idx, C=0.01):
    """Fit a class-balanced logistic probe and return (bal_acc, auc, clf).

    Robust to degenerate splits:
      * If the train split has < 2 classes, no fit is possible: return
        (nan, nan, None).
      * If the test split has < 2 classes, the fit completes but AUROC is
        undefined: return (nan, nan, clf) so callers that want the trained
        clf can still use it.
    Callers must tolerate clf=None.
    """
    if len(np.unique(y[train_idx])) < 2:
        return float("nan"), float("nan"), None
    clf = LogisticRegression(max_iter=2000, C=C, class_weight="balanced")
    clf.fit(X_layer[train_idx], y[train_idx])
    if len(np.unique(y[test_idx])) < 2:
        return float("nan"), float("nan"), clf
    pred = clf.predict(X_layer[test_idx])
    score = clf.decision_function(X_layer[test_idx])
    return (balanced_accuracy_score(y[test_idx], pred),
            roc_auc_score(y[test_idx], score),
            clf)


def nested_cv_probe(X, y, groups, n_outer=5, n_inner=4):
    """Outer GroupKFold for held-out test acc; inner GroupKFold for layer pick.

    Returns dict with per-layer mean test bal-acc (held-out), test AUC, picked
    layer per outer fold, and the bal-acc evaluated *at the picked layer per
    fold* (the honest selectivity number).
    """
    n_layers = X.shape[1]
    n_outer = min(n_outer, len(np.unique(groups)))
    if n_outer < 2:
        return None
    outer = GroupKFold(n_splits=n_outer)
    held_out_bal_at_picked = []
    held_out_auc_at_picked = []
    picked_layers = []
    per_layer_test_bal = np.zeros((n_outer, n_layers))
    per_layer_test_auc = np.zeros((n_outer, n_layers))

    def _bal_only(L, tr_abs, va_abs):
        bal, _, _ = _fit_eval_layer(X[:, L], y, tr_abs, va_abs)
        return L, bal

    def _bal_and_auc(L, tr_abs, va_abs):
        bal, auc, _ = _fit_eval_layer(X[:, L], y, tr_abs, va_abs)
        return L, bal, auc

    for fold_i, (tr, te) in enumerate(outer.split(X[:, 0], y, groups)):
        # Inner CV on training portion: average bal_acc per layer
        g_tr = groups[tr]
        n_inner_eff = min(n_inner, len(np.unique(g_tr)))
        layer_inner = np.zeros(n_layers)
        if n_inner_eff < 2:
            # Not enough groups to split; pick layer by training acc directly
            results = Parallel(n_jobs=_N_JOBS)(
                delayed(_bal_only)(L, tr, tr) for L in range(n_layers)
            )
            for L, bal in results:
                layer_inner[L] = bal
        else:
            inner_splits = list(GroupKFold(n_splits=n_inner_eff).split(X[tr, 0], y[tr], g_tr))
            tasks = [(L, tr[i_tr], tr[i_va])
                     for i_tr, i_va in inner_splits
                     for L in range(n_layers)]
            results = Parallel(n_jobs=_N_JOBS)(
                delayed(_bal_only)(L, ta, va) for L, ta, va in tasks
            )
            for L, bal in results:
                if not np.isnan(bal):
                    layer_inner[L] += bal
            layer_inner /= n_inner_eff
        L_star = int(np.argmax(layer_inner))
        picked_layers.append(L_star)

        # Evaluate every layer on held-out test (for the curve)
        results = Parallel(n_jobs=_N_JOBS)(
            delayed(_bal_and_auc)(L, tr, te) for L in range(n_layers)
        )
        for L, bal, auc in results:
            per_layer_test_bal[fold_i, L] = bal
            per_layer_test_auc[fold_i, L] = auc
        held_out_bal_at_picked.append(per_layer_test_bal[fold_i, L_star])
        held_out_auc_at_picked.append(per_layer_test_auc[fold_i, L_star])

    return {
        "n_outer": n_outer,
        "n_layers": n_layers,
        "picked_layers": picked_layers,
        "per_layer_test_bal_mean": np.nanmean(per_layer_test_bal, axis=0),
        "per_layer_test_bal_std": np.nanstd(per_layer_test_bal, axis=0),
        "per_layer_test_auc_mean": np.nanmean(per_layer_test_auc, axis=0),
        "held_out_bal_at_picked_mean": float(np.nanmean(held_out_bal_at_picked)),
        "held_out_bal_at_picked_std": float(np.nanstd(held_out_bal_at_picked)),
        "held_out_auc_at_picked_mean": float(np.nanmean(held_out_auc_at_picked)),
    }


def shuffle_baseline_bootstrap(X, y, groups, layer, n_perms=100, n_splits=5,
                               seed=0):
    """Permutation distribution of held-out bal-acc at one layer."""
    rng = np.random.default_rng(seed)
    n_splits = min(n_splits, len(np.unique(groups)))
    if n_splits < 2:
        return None
    accs = []
    for _ in range(n_perms):
        y_perm = rng.permutation(y)
        cv = GroupKFold(n_splits=n_splits)
        fold_accs = []
        for tr, te in cv.split(X[:, layer], y_perm, groups):
            if len(np.unique(y_perm[tr])) < 2 or len(np.unique(y_perm[te])) < 2:
                continue
            bal, _, _ = _fit_eval_layer(X[:, layer], y_perm, tr, te)
            if not np.isnan(bal):
                fold_accs.append(bal)
        if fold_accs:
            accs.append(np.mean(fold_accs))
    if not accs:
        return None
    return {
        "n_perms": len(accs),
        "mean": float(np.mean(accs)),
        "ci_lo": float(np.percentile(accs, 2.5)),
        "ci_hi": float(np.percentile(accs, 97.5)),
    }


def question_bootstrap_selectivity(X, y, groups, layer, baseline_mean,
                                   n_boot=200, seed=0):
    """Resample at the question_id level. Selectivity = bal_acc - baseline_mean.
    Returns mean and 95% CI of selectivity."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    sels = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in sampled])
        if len(np.unique(y[idx])) < 2:
            continue
        n_groups_resample = len(np.unique(groups[idx]))
        n_splits = min(5, n_groups_resample)
        if n_splits < 2:
            continue
        cv = GroupKFold(n_splits=n_splits)
        bals = []
        for tr, te in cv.split(X[idx, layer], y[idx], groups[idx]):
            if len(np.unique(y[idx][tr])) < 2 or len(np.unique(y[idx][te])) < 2:
                continue
            bal, _, _ = _fit_eval_layer(X[idx, layer], y[idx], tr, te)
            if not np.isnan(bal):
                bals.append(bal)
        if bals:
            sels.append(np.mean(bals) - baseline_mean)
    if not sels:
        return None
    return {
        "n_boot": len(sels),
        "mean": float(np.mean(sels)),
        "ci_lo": float(np.percentile(sels, 2.5)),
        "ci_hi": float(np.percentile(sels, 97.5)),
    }


def fit_full_probe(X_layer, y, C=0.01):
    """Fit a class-balanced logistic on all data; return unit-norm direction."""
    clf = LogisticRegression(max_iter=2000, C=C, class_weight="balanced")
    clf.fit(X_layer, y)
    w = clf.coef_[0].astype(np.float32)
    n = float(np.linalg.norm(w))
    if n == 0.0:
        return None, clf
    return w / n, clf


def orthogonal_complement_probe(X, y, groups, layer, d):
    """Project activations onto I - dd^T at `layer` and re-fit the probe."""
    d = d / np.linalg.norm(d)
    X_layer = X[:, layer]
    proj = (X_layer @ d)[:, None] * d
    X_perp = X_layer - proj  # [n, d_model]
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        return None
    cv = GroupKFold(n_splits=n_splits)
    bals, aucs = [], []
    for tr, te in cv.split(X_perp, y, groups):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        clf = LogisticRegression(max_iter=2000, C=0.01, class_weight="balanced")
        clf.fit(X_perp[tr], y[tr])
        pred = clf.predict(X_perp[te])
        score = clf.decision_function(X_perp[te])
        bals.append(balanced_accuracy_score(y[te], pred))
        aucs.append(roc_auc_score(y[te], score))
    if not bals:
        return None
    return {"bal_acc": float(np.mean(bals)), "auc": float(np.mean(aucs))}


def random_direction_baseline(X, y, groups, layer, n_dirs=1000, seed=0):
    """Null distribution of held-out bal-acc from random unit directions
    at one (anchor, layer). For each sampled direction r ~ Uniform(S^{d-1}),
    project activations onto r, fit a 1-D class-balanced logistic under the
    same GroupKFold protocol, and record held-out bal-acc and AUROC.
    Returns the null distributions plus summary percentiles. Cheap because
    each fit is on a 1-D feature."""
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        return None
    X_layer = X[:, layer]
    n, d = X_layer.shape
    rng = np.random.default_rng(seed)

    # Pre-compute fold splits so the null and the real probe see the same
    # held-out structure (we pass the original X_layer's group structure).
    splits = list(GroupKFold(n_splits=n_splits).split(X_layer, y, groups))

    bals, aucs = [], []
    for _ in range(n_dirs):
        r = rng.normal(size=d).astype(np.float32)
        r /= max(float(np.linalg.norm(r)), 1e-12)
        proj = (X_layer @ r).reshape(-1, 1)
        fold_bals, fold_aucs = [], []
        for tr, te in splits:
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                continue
            clf = LogisticRegression(max_iter=200, C=1.0,
                                     class_weight="balanced")
            clf.fit(proj[tr], y[tr])
            pred = clf.predict(proj[te])
            score = clf.decision_function(proj[te])
            fold_bals.append(balanced_accuracy_score(y[te], pred))
            fold_aucs.append(roc_auc_score(y[te], score))
        if fold_bals:
            bals.append(float(np.mean(fold_bals)))
            aucs.append(float(np.mean(fold_aucs)))
    if not bals:
        return None
    bals = np.asarray(bals)
    aucs = np.asarray(aucs)
    return {
        "n_dirs": int(len(bals)),
        "bal_acc_mean": float(bals.mean()),
        "bal_acc_p95": float(np.percentile(bals, 95)),
        "bal_acc_p99": float(np.percentile(bals, 99)),
        "bal_acc_max": float(bals.max()),
        "auc_mean": float(aucs.mean()),
        "auc_p95": float(np.percentile(aucs, 95)),
        "auc_max": float(aucs.max()),
        # Keep the raw arrays for downstream percentile-of-probe computation.
        "_bals": bals.tolist(),
        "_aucs": aucs.tolist(),
    }


def margin_residualization_held_out(margins, probe_scores_oof, y, groups,
                                    n_outer=5, n_boot=2000, seed=0):
    """Held-out AUROC comparison: margin-only vs (margin + out-of-fold probe).

    Mirrors `probe_plus_metadata_baseline` but with the gate logit margin as
    the single comparator feature instead of the metadata block.

    Per outer GroupKFold fold: fit a class-balanced logistic on margin alone
    and on [margin, probe_oof] using the training portion, store predicted
    probabilities on the held-out portion. Compute held-out AUROC for each
    model on concatenated OOF predictions and a question-level paired
    bootstrap on the AUROC delta.

    `probe_scores_oof` must already be out-of-fold scores at the same anchor
    and layer (e.g. from `_held_out_probe_scores`). Rows where margin is None
    or probe_score is NaN are dropped.
    """
    margins = np.asarray(margins, dtype=object)
    probe_scores_oof = np.asarray(probe_scores_oof)
    y = np.asarray(y)
    groups = np.asarray(groups)
    keep = np.array([m is not None for m in margins]) & ~np.isnan(probe_scores_oof)
    if keep.sum() < 4:
        return None
    m = np.array([float(x) for x in margins[keep]]).reshape(-1, 1)
    p = probe_scores_oof[keep].reshape(-1, 1)
    y_k = y[keep]
    g_k = groups[keep]
    if len(np.unique(y_k)) < 2:
        return None

    n_outer = min(n_outer, len(np.unique(g_k)))
    if n_outer < 2:
        return None

    cv = GroupKFold(n_splits=n_outer)
    pred_margin = np.full(len(y_k), np.nan)
    pred_joint  = np.full(len(y_k), np.nan)
    for tr, te in cv.split(m, y_k, g_k):
        if len(np.unique(y_k[tr])) < 2:
            continue
        # margin-only: standardize margin within fold
        m_mu = m[tr].mean(); m_sd = m[tr].std() or 1.0
        mtr = (m[tr] - m_mu) / m_sd
        mte = (m[te] - m_mu) / m_sd
        clf_m = LogisticRegression(max_iter=2000, C=1.0,
                                   class_weight="balanced")
        clf_m.fit(mtr, y_k[tr])
        pred_margin[te] = clf_m.predict_proba(mte)[:, 1]
        # joint: standardize both
        Xj_tr = np.column_stack([mtr, p[tr]])
        Xj_te = np.column_stack([mte, p[te]])
        clf_j = LogisticRegression(max_iter=2000, C=1.0,
                                   class_weight="balanced")
        clf_j.fit(Xj_tr, y_k[tr])
        pred_joint[te] = clf_j.predict_proba(Xj_te)[:, 1]

    valid = ~np.isnan(pred_margin) & ~np.isnan(pred_joint)
    if valid.sum() < 4 or len(np.unique(y_k[valid])) < 2:
        return None
    yv = y_k[valid]; pm = pred_margin[valid]; pj = pred_joint[valid]
    gv = g_k[valid]
    auroc_base = float(roc_auc_score(yv, pm))
    auroc_full = float(roc_auc_score(yv, pj))

    rng = np.random.default_rng(seed)
    unique_groups = np.unique(gv)
    deltas = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_groups, size=len(unique_groups),
                             replace=True)
        idx = np.concatenate([np.where(gv == gg)[0] for gg in sampled])
        if len(np.unique(yv[idx])) < 2:
            continue
        try:
            d = (roc_auc_score(yv[idx], pj[idx])
                 - roc_auc_score(yv[idx], pm[idx]))
        except ValueError:
            continue
        deltas.append(d)
    if not deltas:
        return None
    deltas = np.asarray(deltas)
    return {
        "n": int(valid.sum()),
        "n_outer_folds": int(n_outer),
        "auroc_margin_only": auroc_base,
        "auroc_margin_plus_probe": auroc_full,
        "delta_auroc": float(auroc_full - auroc_base),
        "delta_auroc_ci_lo": float(np.percentile(deltas, 2.5)),
        "delta_auroc_ci_hi": float(np.percentile(deltas, 97.5)),
        "p_value_one_sided": float((deltas <= 0).mean()),
        "n_boot": int(len(deltas)),
    }


# =============================================================================
# Confound baselines (methodology_additions.md)
# =============================================================================

def _standardize(M_train, M_test):
    mu = M_train.mean(axis=0)
    sd = M_train.std(axis=0)
    sd[sd == 0] = 1.0
    return (M_train - mu) / sd, (M_test - mu) / sd


def metadata_only_baseline(M, y, groups, n_outer=5, C=1.0):
    """Held-out bal-acc / AUC for a logistic on metadata features alone.
    Uses the same outer GroupKFold as the probe so numbers are comparable."""
    n_outer = min(n_outer, len(np.unique(groups)))
    if n_outer < 2:
        return None
    outer = GroupKFold(n_splits=n_outer)
    bals, aucs = [], []
    for tr, te in outer.split(M, y, groups):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        Mtr, Mte = _standardize(M[tr], M[te])
        clf = LogisticRegression(max_iter=2000, C=C, class_weight="balanced")
        clf.fit(Mtr, y[tr])
        pred = clf.predict(Mte)
        score = clf.decision_function(Mte)
        bals.append(balanced_accuracy_score(y[te], pred))
        aucs.append(roc_auc_score(y[te], score))
    if not bals:
        return None
    return {
        "n_folds": len(bals),
        "bal_acc_mean": float(np.mean(bals)),
        "bal_acc_std": float(np.std(bals)),
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
    }


def _held_out_probe_scores(X, y, groups, layer, n_outer=5):
    """Cross-validated probe scores at one layer: each row scored by a probe
    trained on a fold that excluded its question_id."""
    n_outer = min(n_outer, len(np.unique(groups)))
    if n_outer < 2:
        return None
    scores = np.full(len(y), np.nan, dtype=np.float64)
    cv = GroupKFold(n_splits=n_outer)
    for tr, te in cv.split(X[:, layer], y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        clf = LogisticRegression(max_iter=2000, C=0.01, class_weight="balanced")
        clf.fit(X[tr, layer], y[tr])
        scores[te] = clf.decision_function(X[te, layer])
    return scores


def probe_plus_metadata_baseline(M, probe_scores, y, groups, n_outer=5,
                                 n_boot=2000, seed=0):
    """Held-out comparison: does adding the (held-out) probe score to
    metadata improve a logistic classifier?

    Both `metadata-only` and `metadata+probe` are scored via cross-validated
    out-of-fold predictions on the same outer GroupKFold used everywhere else,
    so the AUROC delta is an honest held-out comparison rather than the
    in-sample fit that the original implementation produced. Significance is
    estimated with a question-level paired bootstrap on the AUROC delta.
    """
    keep = ~np.isnan(probe_scores)
    if keep.sum() < 4:
        return None
    M_k = M[keep]
    p_k = probe_scores[keep]
    y_k = y[keep]
    g_k = groups[keep]
    if len(np.unique(y_k)) < 2:
        return None

    n_outer = min(n_outer, len(np.unique(g_k)))
    if n_outer < 2:
        return None

    # Out-of-fold predictions for both models on the same GroupKFold splits.
    cv = GroupKFold(n_splits=n_outer)
    pred_meta = np.full(len(y_k), np.nan, dtype=np.float64)
    pred_joint = np.full(len(y_k), np.nan, dtype=np.float64)
    for tr, te in cv.split(M_k, y_k, g_k):
        if len(np.unique(y_k[tr])) < 2:
            continue
        Mtr_s, Mte_s = _standardize(M_k[tr], M_k[te])
        clf_m = LogisticRegression(max_iter=2000, C=1.0,
                                   class_weight="balanced")
        clf_m.fit(Mtr_s, y_k[tr])
        pred_meta[te] = clf_m.predict_proba(Mte_s)[:, 1]

        Xj_tr = np.column_stack([Mtr_s, p_k[tr]])
        Xj_te = np.column_stack([Mte_s, p_k[te]])
        clf_j = LogisticRegression(max_iter=2000, C=1.0,
                                   class_weight="balanced")
        clf_j.fit(Xj_tr, y_k[tr])
        pred_joint[te] = clf_j.predict_proba(Xj_te)[:, 1]

    valid = ~np.isnan(pred_meta) & ~np.isnan(pred_joint)
    if valid.sum() < 4 or len(np.unique(y_k[valid])) < 2:
        return None
    y_v = y_k[valid]; pm = pred_meta[valid]; pj = pred_joint[valid]
    g_v = g_k[valid]

    auroc_base = float(roc_auc_score(y_v, pm))
    auroc_full = float(roc_auc_score(y_v, pj))

    # Question-level paired bootstrap on the held-out AUROC delta.
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(g_v)
    deltas = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_groups, size=len(unique_groups),
                             replace=True)
        idx = np.concatenate([np.where(g_v == gg)[0] for gg in sampled])
        if len(np.unique(y_v[idx])) < 2:
            continue
        try:
            d = (roc_auc_score(y_v[idx], pj[idx])
                 - roc_auc_score(y_v[idx], pm[idx]))
        except ValueError:
            continue
        deltas.append(d)
    if not deltas:
        return None
    deltas = np.asarray(deltas)
    ci_lo = float(np.percentile(deltas, 2.5))
    ci_hi = float(np.percentile(deltas, 97.5))
    # One-sided bootstrap p-value: probability that delta <= 0 under
    # resampling.
    p_val = float((deltas <= 0).mean())
    return {
        "n": int(valid.sum()),
        "n_outer_folds": int(n_outer),
        "auroc_metadata_only": auroc_base,
        "auroc_metadata_plus_probe": auroc_full,
        "delta_auroc": float(auroc_full - auroc_base),
        "delta_auroc_ci_lo": ci_lo,
        "delta_auroc_ci_hi": ci_hi,
        "p_value_one_sided": p_val,
        "n_boot": int(len(deltas)),
    }


def within_round_analysis(X, y, groups, terminal_rounds, layer,
                          min_per_class=3, pool_deep_from=2):
    """Per-terminal-round bal-acc at one (anchor, layer). Held-out via
    GroupKFold within each round subset; rounds with < min_per_class TC or FC
    are skipped. Rounds at or above `pool_deep_from` are also reported as a
    pooled `deep` bucket so deep-round signal can be evaluated even when no
    single deep round clears the per-round floor."""
    rounds = sorted(np.unique(terminal_rounds).tolist())

    def _eval(mask, label):
        ys = y[mask]
        n_pos = int(ys.sum()); n_neg = len(ys) - n_pos
        entry = {"round": label, "n_tc": n_pos, "n_fc": n_neg,
                 "bal_acc": None, "auc": None}
        if n_pos < min_per_class or n_neg < min_per_class:
            entry["skipped"] = "insufficient class balance"
            return entry
        Xs = X[mask][:, layer]
        gs = groups[mask]
        n_splits = min(5, len(np.unique(gs)))
        if n_splits < 2:
            entry["skipped"] = "too few question groups"
            return entry
        cv = GroupKFold(n_splits=n_splits)
        bals, aucs = [], []
        for tr, te in cv.split(Xs, ys, gs):
            if len(np.unique(ys[tr])) < 2 or len(np.unique(ys[te])) < 2:
                continue
            bal, auc, _ = _fit_eval_layer(Xs, ys, tr, te)
            if not np.isnan(bal):
                bals.append(bal); aucs.append(auc)
        entry["bal_acc"] = float(np.mean(bals)) if bals else None
        entry["auc"] = float(np.mean(aucs)) if aucs else None
        entry["n_folds"] = len(bals)
        return entry

    out = [_eval(terminal_rounds == r, int(r)) for r in rounds]
    deep_mask = terminal_rounds >= pool_deep_from
    if deep_mask.any():
        out.append(_eval(deep_mask, f"deep (>={pool_deep_from})"))
    return out


# =============================================================================
# Orchestration
# =============================================================================

def _save_probe_direction(path, direction, mu_tc, mu_fc, layer, anchor, n_tc, n_fc):
    np.savez(path,
             direction=direction.astype(np.float32),
             mu_tc=np.float32(mu_tc),
             mu_fc=np.float32(mu_fc),
             layer=np.int32(layer),
             anchor=np.array(anchor),
             n_tc=np.int32(n_tc),
             n_fc=np.int32(n_fc))
    print(f"  Saved probe direction: {path}")


def run_tc_vs_fc_full_protocol(runs_dir, acts_dir, save_dir, n_perms=100,
                               n_boot=200):
    print("=" * 60)
    print("STAGE-1 + STAGE-3 PROTOCOL: TC vs FC")
    print("  Confirmatory: nested GroupKFold, fold-picked layer per outer fold")
    print("  Exploratory:  argmax of held-out per-layer mean curve, fixed L*")
    print("  + shuffle baseline, question-bootstrap CIs, layer sweep,")
    print("    orthogonal-complement re-probe, random-direction null,")
    print("    held-out margin residualization, metadata baselines, within-round")
    print("=" * 60)

    summary = {
        # Confirmatory: per-anchor nested-CV fold-picked metrics.
        "confirmatory_per_anchor": {},
        # Exploratory: argmax-of-held-out-curve fixed-layer diagnostics.
        "exploratory_per_anchor": {},
        # Best confirmatory anchor (by held-out bal-acc at fold-picked layers).
        "best_confirmatory": None,
        # Anchor/layer used for downstream fixed-layer diagnostics. Selected
        # exploratorily from the held-out test curve, NOT pre-locked.
        "downstream_evaluation": None,
        # Legacy alias of downstream_evaluation.anchor_layer for back-compat
        # with `probe_direction.npz` consumers. Marked exploratory.
        "best": None,
    }

    # Phase 1: per-anchor nested CV. Build both confirmatory and exploratory
    # per-anchor blocks; pick downstream (anchor, layer) exploratorily.
    best_conf = {"anchor": None, "held_out_bal": -1.0}
    best_explor = {"anchor": None, "layer": None, "bal_acc": -1.0}
    anchor_cache = {}  # anchor -> (X, y, groups, margins, run_ids, meta_rows, term_rounds)

    for anchor in PRIMARY_ANCHORS:
        X, y, g, margins, run_ids, meta_rows, term_rounds = load_data_with_meta(
            runs_dir, acts_dir, anchor, ("TC", "FC")
        )
        if X is None:
            print(f"\n  {anchor}: no data on disk")
            continue
        n_pos = int(y.sum()); n_neg = len(y) - n_pos
        print(f"\n  {anchor}: n={len(y)}  TC={n_pos}  FC={n_neg}")
        if n_pos < 3 or n_neg < 3:
            print(f"    Skipping (need >=3 of each class)")
            continue
        anchor_cache[anchor] = (X, y, g, margins, run_ids, meta_rows, term_rounds)
        result = nested_cv_probe(X, y, g)
        if result is None:
            print(f"    Nested CV unavailable (too few groups)")
            continue
        held_out_bal = result["held_out_bal_at_picked_mean"]
        held_out_auc = result["held_out_auc_at_picked_mean"]
        print(f"    [confirmatory] held-out bal-acc at fold-picked layer: "
              f"{held_out_bal:.3f} +/- {result['held_out_bal_at_picked_std']:.3f}")
        print(f"    [confirmatory] held-out AUROC at fold-picked layer: "
              f"{held_out_auc:.3f}")
        print(f"    [confirmatory] picked layers across folds: "
              f"{result['picked_layers']}")
        layer_curve = result["per_layer_test_bal_mean"]
        auc_curve = result["per_layer_test_auc_mean"]
        L_star = int(np.argmax(layer_curve))
        print(f"    [exploratory]  argmax of held-out per-layer mean curve: "
              f"L{L_star}  bal-acc={layer_curve[L_star]:.3f}  AUROC={auc_curve[L_star]:.3f}")

        summary["confirmatory_per_anchor"][anchor] = {
            "n_tc": n_pos, "n_fc": n_neg,
            "picked_layers_per_fold": result["picked_layers"],
            "n_unique_picked_layers": int(len(set(result["picked_layers"]))),
            "held_out_bal_at_picked_mean": float(held_out_bal),
            "held_out_bal_at_picked_std":  float(result["held_out_bal_at_picked_std"]),
            "held_out_auc_at_picked_mean": float(held_out_auc),
        }
        summary["exploratory_per_anchor"][anchor] = {
            "selection_basis": "argmax of held-out per-layer mean balanced-accuracy curve (test-selected)",
            "argmax_layer": L_star,
            "argmax_bal_acc": float(layer_curve[L_star]),
            "argmax_auc":     float(auc_curve[L_star]),
            "per_layer_test_bal_mean": result["per_layer_test_bal_mean"],
            "per_layer_test_bal_std":  result["per_layer_test_bal_std"],
            "per_layer_test_auc_mean": result["per_layer_test_auc_mean"],
        }

        if held_out_bal > best_conf["held_out_bal"]:
            best_conf = {"anchor": anchor,
                         "held_out_bal": float(held_out_bal),
                         "held_out_auc": float(held_out_auc)}
        if layer_curve[L_star] > best_explor["bal_acc"]:
            best_explor = {"anchor": anchor, "layer": L_star,
                           "bal_acc": float(layer_curve[L_star])}

    if best_explor["anchor"] is None:
        print("\nNo anchor cleared the n_pos>=3 / n_neg>=3 floor. Exiting Stage 1.")
        return summary

    summary["best_confirmatory"] = best_conf
    print(f"\n  [confirmatory] best anchor by held-out bal-acc at fold-picked "
          f"layers: {best_conf['anchor']} (bal-acc={best_conf['held_out_bal']:.3f}, "
          f"AUROC={best_conf['held_out_auc']:.3f})")
    print(f"  [exploratory]  downstream (anchor, layer) selected from held-out "
          f"curve: ({best_explor['anchor']}, L{best_explor['layer']})  "
          f"bal-acc={best_explor['bal_acc']:.3f}  -- TEST-SELECTED, EXPLORATORY")
    # Keep `best` legacy field; clearly note it is exploratory.
    summary["best"] = {**best_explor,
                       "selection_basis": "exploratory: argmax of held-out per-layer mean curve"}
    best = best_explor

    # =========================================================================
    # Downstream evaluation: all of the following diagnostics are computed at
    # the EXPLORATORY (test-selected) (anchor, layer). Treat their numerical
    # values as exploratory unless the (anchor, layer) was pre-locked from a
    # prior dataset.
    # =========================================================================
    downstream = {
        "anchor": best_explor["anchor"],
        "layer": int(best_explor["layer"]),
        "selection_basis": "exploratory: argmax of held-out per-layer mean balanced-accuracy curve",
        "exploratory_bal_acc_at_anchor_layer": float(best_explor["bal_acc"]),
    }
    summary["downstream_evaluation"] = downstream

    # Phase 2: shuffle baseline + question-bootstrap CI at best (anchor, layer).
    X, y, g, margins, run_ids, meta_rows, term_rounds = anchor_cache[best["anchor"]]
    L_star = best["layer"]

    # Compute out-of-fold (held-out) probe scores once; used by the random-
    # direction null comparison (AUC) and the held-out margin residualization.
    p_oof = _held_out_probe_scores(X, y, g, L_star)
    if p_oof is not None:
        valid_oof = ~np.isnan(p_oof)
        if valid_oof.sum() >= 4 and len(np.unique(y[valid_oof])) >= 2:
            probe_auc_oof = float(roc_auc_score(y[valid_oof], p_oof[valid_oof]))
        else:
            probe_auc_oof = None
    else:
        probe_auc_oof = None
    downstream["probe_auc_oof"] = probe_auc_oof

    print(f"\n  Bootstrapped shuffle baseline ({n_perms} perms)...")
    shuf = shuffle_baseline_bootstrap(X, y, g, L_star, n_perms=n_perms)
    if shuf:
        print(f"    bal-acc baseline: mean={shuf['mean']:.3f} "
              f"95% CI=[{shuf['ci_lo']:.3f}, {shuf['ci_hi']:.3f}]")
        summary["shuffle_baseline"] = shuf
    else:
        shuf = {"mean": 0.5, "ci_lo": 0.5, "ci_hi": 0.5, "n_perms": 0}

    print(f"  Question-level bootstrap selectivity ({n_boot} resamples)...")
    sel_ci = question_bootstrap_selectivity(X, y, g, L_star, shuf["mean"],
                                            n_boot=n_boot)
    if sel_ci:
        print(f"    selectivity: mean={sel_ci['mean']:+.3f} "
              f"95% CI=[{sel_ci['ci_lo']:+.3f}, {sel_ci['ci_hi']:+.3f}]")
        summary["selectivity_ci"] = sel_ci

    # Phase 3: +/- 2 layer specificity sweep at the best anchor.
    print(f"\n  +/- 2 layer specificity sweep at {best['anchor']}:")
    sweep = []
    for L in range(max(0, L_star - 2), min(X.shape[1], L_star + 3)):
        sub = nested_cv_probe(X, y, g)
        layer_bal = sub["per_layer_test_bal_mean"][L]
        sweep.append({"layer": int(L), "bal_acc": float(layer_bal)})
        marker = " <-- L*" if L == L_star else ""
        print(f"    L{L:>3d}: bal-acc={layer_bal:.3f}{marker}")
    summary["specificity_sweep"] = sweep

    # Phase 4: orthogonal-complement re-probe.
    direction, clf_full = fit_full_probe(X[:, L_star], y)
    if direction is None:
        print("\n  Probe direction is degenerate; skipping orthogonal complement.")
        return summary

    mu_tc = float(np.mean(X[y == 1, L_star] @ direction))
    mu_fc = float(np.mean(X[y == 0, L_star] @ direction))
    print(f"\n  TC mean projection on d: {mu_tc:+.3f}")
    print(f"  FC mean projection on d: {mu_fc:+.3f}")

    print(f"\n  Orthogonal-complement re-probe at {best['anchor']} L{L_star}:")
    oc = orthogonal_complement_probe(X, y, g, L_star, direction)
    if oc:
        drop = best["bal_acc"] - oc["bal_acc"]
        print(f"    full-space bal-acc:   {best['bal_acc']:.3f}")
        print(f"    orthogonal bal-acc:   {oc['bal_acc']:.3f}  (drop {drop:+.3f})")
        print(f"    orthogonal auc:       {oc['auc']:.3f}")
        summary["orthogonal_complement"] = {
            "full_bal_acc": best["bal_acc"],
            "orthogonal_bal_acc": oc["bal_acc"],
            "orthogonal_auc": oc["auc"],
            "drop": float(drop),
        }

    # Phase 4b: random-direction baseline (null distribution of probe-direction
    # held-out performance from N random unit vectors in d_model space). The
    # null's per-direction statistic is a per-fold mean of bal-acc / AUROC
    # under the same GroupKFold splits as the probe. We compare the probe's
    # held-out per-fold-mean values (NOT in-sample) to that null.
    print(f"\n  Random-direction baseline at {best['anchor']} L{L_star} "
          f"(N=1000):")
    rd = random_direction_baseline(X, y, g, L_star, n_dirs=1000)
    if rd:
        rb = np.asarray(rd["_bals"])
        ra = np.asarray(rd["_aucs"])
        probe_bal_per_fold_mean = float(best_explor["bal_acc"])  # held-out per-fold mean
        probe_auc_per_fold_mean = float(
            summary["exploratory_per_anchor"][best["anchor"]]["argmax_auc"]
        )  # also a held-out per-fold mean from nested_cv_probe
        probe_pct_bal = float((rb < probe_bal_per_fold_mean).mean()) * 100
        probe_pct_auc = float((ra < probe_auc_per_fold_mean).mean()) * 100
        print(f"    null bal-acc: mean={rd['bal_acc_mean']:.3f}  "
              f"p95={rd['bal_acc_p95']:.3f}  p99={rd['bal_acc_p99']:.3f}  "
              f"max={rd['bal_acc_max']:.3f}")
        print(f"    null auc:     mean={rd['auc_mean']:.3f}  "
              f"p95={rd['auc_p95']:.3f}  max={rd['auc_max']:.3f}")
        print(f"    probe per-fold-mean bal-acc {probe_bal_per_fold_mean:.3f} "
              f"-> {probe_pct_bal:.1f} percentile of null")
        print(f"    probe per-fold-mean AUROC   {probe_auc_per_fold_mean:.3f} "
              f"-> {probe_pct_auc:.1f} percentile of null")
        if probe_auc_oof is not None:
            print(f"    (also: probe out-of-fold concatenated AUROC = "
                  f"{probe_auc_oof:.3f})")
        summary["random_direction_baseline"] = {
            k: v for k, v in rd.items() if not k.startswith("_")
        }
        summary["random_direction_baseline"].update({
            "probe_bal_acc_per_fold_mean": probe_bal_per_fold_mean,
            "probe_bal_acc_percentile":    probe_pct_bal,
            "probe_auc_per_fold_mean":     probe_auc_per_fold_mean,
            "probe_auc_percentile":        probe_pct_auc,
            "probe_auc_oof_concat":        probe_auc_oof,
            "comparison_basis": ("Probe per-fold-mean held-out metrics under "
                                 "the same GroupKFold splits as the null. "
                                 "OOF concatenated AUROC also reported for "
                                 "transparency."),
        })
    else:
        print("    Skipped: too few groups for GroupKFold.")

    # Phase 5: margin residualization (held-out, OOF probe).
    print(f"\n  Held-out margin residualization at {best['anchor']} L{L_star}")
    print("    (gate logit margin alone vs margin + out-of-fold probe score)")
    if p_oof is None:
        print("    Skipped: insufficient groups for OOF probe scores.")
    else:
        mr = margin_residualization_held_out(margins, p_oof, y, g,
                                             n_outer=5, n_boot=2000)
        if mr:
            print(f"    n_usable={mr['n']}")
            print(f"    held-out AUROC margin-only:    {mr['auroc_margin_only']:.3f}")
            print(f"    held-out AUROC margin+probe:   {mr['auroc_margin_plus_probe']:.3f}")
            print(f"    delta AUROC:                   {mr['delta_auroc']:+.3f}  "
                  f"95% CI=[{mr['delta_auroc_ci_lo']:+.3f}, {mr['delta_auroc_ci_hi']:+.3f}]")
            print(f"    one-sided bootstrap p-value:   {mr['p_value_one_sided']:.4f}  "
                  f"({mr['n_boot']} resamples)")
            summary["margin_residualization_held_out"] = mr
        else:
            print("    Skipped: too few usable rows.")

    # Phase 5b: confound baselines (methodology_additions.md section 1).
    print("\n  --- Confound baselines ---")
    M, feature_names = encode_metadata(meta_rows)
    print(f"  Metadata features ({M.shape[1]}): {feature_names}")

    print("\n  Baseline 1: metadata-only logistic (subject one-hot, "
          "terminal_round, p/c/j seq lens, judge_margin, n_critic_issues, "
          "answer_length)")
    meta_only = metadata_only_baseline(M, y, g)
    if meta_only:
        print(f"    held-out bal-acc: {meta_only['bal_acc_mean']:.3f} "
              f"+/- {meta_only['bal_acc_std']:.3f}  "
              f"(probe: {best['bal_acc']:.3f})")
        print(f"    held-out AUC:     {meta_only['auc_mean']:.3f} "
              f"+/- {meta_only['auc_std']:.3f}")
        summary["metadata_only_baseline"] = meta_only
    else:
        print("    Skipped: too few groups for nested CV.")

    print(f"\n  Baseline 2: probe (held-out scores) + metadata at "
          f"{best['anchor']} L{L_star}")
    held_out_probe_scores = _held_out_probe_scores(X, y, g, L_star)
    if held_out_probe_scores is not None:
        pmm = probe_plus_metadata_baseline(M, held_out_probe_scores, y, g)
        if pmm:
            print(f"    n_usable={pmm['n']}")
            print(f"    held-out AUROC metadata-only:   {pmm['auroc_metadata_only']:.3f}")
            print(f"    held-out AUROC metadata+probe:  {pmm['auroc_metadata_plus_probe']:.3f}")
            print(f"    delta AUROC:                    {pmm['delta_auroc']:+.3f}  "
                  f"95% CI=[{pmm['delta_auroc_ci_lo']:+.3f}, {pmm['delta_auroc_ci_hi']:+.3f}]")
            print(f"    one-sided bootstrap p-value:    {pmm['p_value_one_sided']:.4f}  "
                  f"({pmm['n_boot']} resamples)")
            summary["probe_plus_metadata"] = pmm
        else:
            print("    Skipped: too few usable rows.")
    else:
        print("    Skipped: not enough groups for held-out probe scores.")

    print(f"\n  Baseline 3: within-round TC vs FC at {best['anchor']} L{L_star}")
    wr = within_round_analysis(X, y, g, term_rounds, L_star)
    for entry in wr:
        if entry.get("bal_acc") is None:
            print(f"    round {entry['round']}: TC={entry['n_tc']} FC={entry['n_fc']}  "
                  f"skipped ({entry.get('skipped')})")
        else:
            print(f"    round {entry['round']}: TC={entry['n_tc']} FC={entry['n_fc']}  "
                  f"bal-acc={entry['bal_acc']:.3f}  AUC={entry['auc']:.3f}  "
                  f"({entry['n_folds']} folds)")
    summary["within_round"] = wr

    # Phase 6: save direction artifact for patch_hle.py.
    direction_path = save_dir / "probe_direction.npz"
    _save_probe_direction(direction_path, direction, mu_tc, mu_fc,
                          L_star, best["anchor"],
                          int((y == 1).sum()), int((y == 0).sum()))
    summary["probe_direction_path"] = str(direction_path)

    # Phase 7: figure of held-out per-layer bal-acc per anchor.
    fig, ax = plt.subplots(figsize=(10, 5))
    for anchor in PRIMARY_ANCHORS:
        if anchor not in anchor_cache:
            continue
        Xa, ya, ga, _, _, _, _ = anchor_cache[anchor]
        res = nested_cv_probe(Xa, ya, ga)
        curve = res["per_layer_test_bal_mean"]
        std = res["per_layer_test_bal_std"]
        color = dict(ANCHOR_SPECS).get(anchor, "#444")
        ax.plot(curve, label=anchor, color=color, lw=2)
        ax.fill_between(np.arange(len(curve)), curve - std, curve + std,
                        color=color, alpha=0.15)
    ax.axhline(shuf["mean"], color="gray", ls=":", alpha=0.7,
               label=f"shuffle baseline ({shuf['mean']:.2f})")
    ax.axhline(0.5, color="black", ls=":", alpha=0.3)
    ax.set_xlabel("Layer"); ax.set_ylabel("Held-out balanced accuracy")
    ax.set_title("TC vs FC: held-out per-layer probe (nested GroupKFold)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_path = save_dir / "probe_tc_vs_fc_held_out.png"
    fig.savefig(fig_path, dpi=150)
    plt.close()
    print(f"\n  Saved figure: {fig_path}")

    # Save full summary JSON.
    summary_path = save_dir / "probe_tc_vs_fc_summary.json"
    summary_serializable = json.loads(json.dumps(summary, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    with open(summary_path, "w") as f:
        json.dump(summary_serializable, f, indent=2)
    print(f"  Saved summary: {summary_path}")
    return summary


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--acts_dir", required=True)
    ap.add_argument("--save_dir", default=None,
                    help="Output dir (default: runs_dir.parent/probing)")
    ap.add_argument("--n_perms", type=int, default=100,
                    help="Number of shuffle permutations for the baseline CI")
    ap.add_argument("--n_boot", type=int, default=200,
                    help="Number of question-level bootstrap resamples")
    ap.add_argument("--skip_legacy", action="store_true",
                    help="Skip the TN/FN, correct-final, round-0 comparisons")
    ap.add_argument("--n_jobs", type=int, default=16,
                    help="Worker count for joblib.Parallel layer-loop dispatch")
    args = ap.parse_args()
    global _N_JOBS
    _N_JOBS = args.n_jobs

    runs_dir = Path(args.runs_dir)
    acts_dir = Path(args.acts_dir)
    save_dir = Path(args.save_dir) if args.save_dir else runs_dir.parent / "probing"
    save_dir.mkdir(parents=True, exist_ok=True)

    outcomes = {}
    for pkl in sorted(runs_dir.glob("*.pkl")):
        rec = _safe_load_pkl(pkl)
        if rec is None: continue
        o = rec.get("outcome", "ungraded")
        outcomes[o] = outcomes.get(o, 0) + 1
    print(f"Available outcomes: {outcomes}")
    print()

    if not args.skip_legacy:
        # Comparison 1: TN vs FN
        print("=" * 60)
        print("COMPARISON 1: TN vs FN (non-converging runs)")
        print("=" * 60)
        anchors_tn_fn = {a: load_data(runs_dir, acts_dir, a, ("FN", "TN"))
                         for a, _ in ANCHOR_SPECS}
        run_comparison("TN vs FN: latent correctness without convergence",
                       "FN (correct, not converged)",
                       "TN (incorrect, not converged)",
                       anchors_tn_fn,
                       str(save_dir / "probe_tn_vs_fn.png"))

        # Comparison 2: Correct vs Incorrect (final round)
        print(); print("=" * 60)
        print("COMPARISON 2: Correct vs Incorrect (final round)")
        print("=" * 60)
        anchors_cf = {a: load_data_by_correctness(runs_dir, acts_dir, a)
                      for a, _ in ANCHOR_SPECS}
        run_comparison("Correct vs Incorrect (final-round activations)",
                       "correct", "incorrect", anchors_cf,
                       str(save_dir / "probe_correct_final.png"))

        # Comparison 3: Correct vs Incorrect (round 0)
        print(); print("=" * 60)
        print("COMPARISON 3: Correct vs Incorrect (round 0)")
        print("=" * 60)
        anchors_r0 = {a: load_data_round0(runs_dir, acts_dir, a)
                      for a, _ in ANCHOR_SPECS}
        run_comparison("Correct vs Incorrect (round-0 activations)",
                       "correct", "incorrect", anchors_r0,
                       str(save_dir / "probe_correct_round0.png"))

    # Comparison 4: TC vs FC -- pre-registered Stage-1 + Stage-3 protocol.
    if outcomes.get("TC", 0) >= 3 and outcomes.get("FC", 0) >= 3:
        print()
        run_tc_vs_fc_full_protocol(runs_dir, acts_dir, save_dir,
                                   n_perms=args.n_perms,
                                   n_boot=args.n_boot)
    else:
        print(f"\nSkipping TC vs FC -- need 3+ of each, "
              f"have TC={outcomes.get('TC',0)} FC={outcomes.get('FC',0)}")

    print(f"\nAll results saved to {save_dir}/")


if __name__ == "__main__":
    main()
