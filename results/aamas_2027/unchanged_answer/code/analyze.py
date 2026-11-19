"""Aggregate-only analysis; no fitting, network, or activation-array access."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

import pickle
ROOT = SOURCE = WORK = Path('restricted_inputs')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class PlainUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        import numpy as np
        if (module, name) == ("torch.torch_version", "TorchVersion"):
            return str
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"}:
            if name in {"_reconstruct", "scalar"}:
                return getattr(np.core.multiarray, name)
        if module == "numpy" and name in {"dtype", "ndarray"}:
            return getattr(np, name)
        raise pickle.UnpicklingError("Non-allowlisted pickle global prohibited")

def plain_load(path):
    with Path(path).open("rb") as f:
        return PlainUnpickler(f).load()

OUT = Path("unchanged_answer_output")
ANSWER = re.compile(r"^[ \t]*ANSWER[ \t]*:[ \t]*(.*?)[ \t]*$", re.I | re.M)
AUDIT_HASH = "f496e1e9f2ea721edf90246564e07c65aa732fa3ba440892adebb0fb5bcfec33"


def answer_value(text: str) -> str | None:
    matches = list(ANSWER.finditer(text))
    return matches[-1].group(1).strip() if matches else None


def unchanged(record: dict) -> bool:
    rounds = record.get("rounds") or []
    if len(rounds) <= 1:
        return False
    initial = answer_value(rounds[0].get("proposer", ""))
    terminal = answer_value(rounds[-1].get("proposer", ""))
    return bool(initial and terminal and initial == terminal)


def auc(y: np.ndarray, score: np.ndarray) -> float:
    positive, negative = score[y == 1], score[y == 0]
    if not len(positive) or not len(negative):
        raise ValueError("Each fold requires both classes")
    delta = positive[:, None] - negative[None, :]
    return float(np.mean((delta > 0) + 0.5 * (delta == 0)))


def evaluate(y, initial, terminal, folds, *, n_boot=2000, seed=20260930):
    if not (np.isfinite(initial).all() and np.isfinite(terminal).all()):
        raise ValueError("Nonfinite held-out scores")
    fold_rows, indices = [], []
    for fold in range(5):
        ids = np.flatnonzero(folds == fold)
        ia, ta = auc(y[ids], initial[ids]), auc(y[ids], terminal[ids])
        indices.append(ids)
        fold_rows.append({"fold": fold, "n": len(ids), "TC": int(y[ids].sum()),
                          "FC": int(len(ids) - y[ids].sum()), "initial_auroc": ia,
                          "terminal_auroc": ta, "delta_auroc": ta - ia})
    rng, draws, invalid = np.random.default_rng(seed), [], 0
    for _ in range(n_boot):
        deltas = []
        for ids in indices:
            sample = rng.choice(ids, size=len(ids), replace=True)
            if len(np.unique(y[sample])) < 2:
                break
            deltas.append(auc(y[sample], terminal[sample]) - auc(y[sample], initial[sample]))
        if len(deltas) != 5:
            invalid += 1
        else:
            draws.append(float(np.mean(deltas)))
    if not draws:
        raise ValueError("No valid bootstrap draws")
    return {"folds": fold_rows,
            "mean_fold_initial_auroc": float(np.mean([r["initial_auroc"] for r in fold_rows])),
            "mean_fold_terminal_auroc": float(np.mean([r["terminal_auroc"] for r in fold_rows])),
            "mean_fold_delta_auroc": float(np.mean([r["delta_auroc"] for r in fold_rows])),
            "delta_ci95": [float(x) for x in np.percentile(draws, [2.5, 97.5])],
            "bootstrap_draws_requested": n_boot, "bootstrap_draws_valid": len(draws),
            "bootstrap_draws_invalid": invalid, "bootstrap_seed": seed}


def validate_join(rows, y, groups):
    if len(rows) != len(y) or len(groups) != len(y):
        raise ValueError("Cohort length mismatch")
    if not np.array_equal(y, [r["label"] for r in rows]):
        raise ValueError("OOF labels do not match temporal rows")
    if not np.array_equal(groups, [r["question_id"] for r in rows]):
        raise ValueError("OOF question ordering does not match temporal rows")
    if len(set(groups)) != len(groups):
        raise ValueError("Repeated question groups require grouped resampling")


def main():
    plan_path = OUT / "ANALYSIS_PLAN.json"
    plan = json.loads(plan_path.read_text())
    if plan["status"] != "frozen_before_subgroup_metric_evaluation":
        raise ValueError("Analysis plan was not frozen")
    amendment_path = OUT / "TECHNICAL_AMENDMENT_SINGLE_LINE.json"
    amendment = json.loads(amendment_path.read_text())
    if amendment["status"] != "frozen_before_amended_subgroup_metric_evaluation":
        raise ValueError("Technical amendment was not frozen")
    result_path = OUT / "aggregate_results_single_line.json"
    if result_path.exists():
        raise FileExistsError("Existing result preserved; do not overwrite")
    oof_path, rows_path = WORK / "fair_temporal_oof.npz", WORK / "temporal_rows.json"
    audit_path = ROOT / "graded_records.jsonl"
    if digest(audit_path) != AUDIT_HASH:
        raise ValueError("Audited label source changed")
    with audit_path.open() as handle:
        audit = {r["run_id"]: r for line in handle if (r := json.loads(line))}
    rows = json.loads(rows_path.read_text())
    with np.load(oof_path, allow_pickle=False) as archive:
        y, folds, groups = archive["y"], archive["fold_ids"], archive["groups"]
        initial, terminal = archive["initial"], archive["terminal"]
    validate_join(rows, y, groups)
    if len(y) != 1436 or int(y.sum()) != 190 or set(folds) != set(range(5)):
        raise ValueError("Expected audited cohort or folds differ")
    include = []
    counts = {"single_round": 0, "multi_round": 0, "missing_answer_value": 0,
              "changed_answer_value": 0, "unchanged_answer_value": 0}
    for row in rows:
        run_id = row["run_id"]
        path = SOURCE / "runs" / (run_id + ".pkl")
        rec = plain_load(path)
        aud = audit[run_id]
        if digest(path) != aud["source"]["pickle_sha256"]:
            raise ValueError("Audited pickle identity mismatch")
        outcome = aud["human_audit"]["final_outcome"]
        if outcome not in {"TC", "FC"} or row["label"] != int(outcome == "TC") or rec.get("outcome") != outcome:
            raise ValueError("Audited outcome mismatch")
        question = rec.get("question")
        if not isinstance(question, str):
            raise ValueError("Expected exact-text question identity")
        group = "text_sha256:" + hashlib.sha256(question.encode("utf-8")).hexdigest()
        if group != row["question_id"]:
            raise ValueError("Record question identity mismatch")
        rounds = rec.get("rounds") or []
        if len(rounds) - 1 != row["final_round"]:
            raise ValueError("Terminal round mismatch")
        matched = unchanged(rec)
        include.append(matched)
        if len(rounds) <= 1:
            counts["single_round"] += 1
        else:
            counts["multi_round"] += 1
            av = answer_value(rounds[0].get("proposer", ""))
            bv = answer_value(rounds[-1].get("proposer", ""))
            counts["missing_answer_value" if not av or not bv else
                   "unchanged_answer_value" if matched else "changed_answer_value"] += 1
    include = np.array(include, dtype=bool)
    result = {"status": "complete", "analysis": "post_hoc_unchanged_final_answer_subgroup",
              "n": int(include.sum()), "TC": int(y[include].sum()),
              "FC": int(include.sum() - y[include].sum()), "eligibility_counts": counts,
              "results": evaluate(y[include], initial[include], terminal[include], folds[include]),
              "validation": {"audited_pickle_and_outcome_matches": len(rows),
                             "exact_question_id_and_oof_order_matches": len(rows),
                             "question_groups_unique": True, "no_refitting": True},
              "input_sha256": {"analysis_plan": digest(plan_path), "technical_amendment": digest(amendment_path), "oof": digest(oof_path),
                               "temporal_rows": digest(rows_path), "audited_ledger": digest(audit_path),
                               "analysis_code": digest(Path(__file__))},
              "uncertainty_scope": "Paired question bootstrap within fixed fitted outer folds; excludes training and selection uncertainty.",
              "interpretation": "Post-hoc subgroup with literal equality of final ANSWER values; reasoning and context may change. This is not a matched-context control or causal identification."}
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"n": result["n"], "TC": result["TC"], "FC": result["FC"], "results": result["results"]}, indent=2))


if __name__ == "__main__":
    import argparse, shutil
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    ROOT = SOURCE = WORK = args.inputs.resolve()
    OUT = args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('ANALYSIS_PLAN.json', 'TECHNICAL_AMENDMENT_SINGLE_LINE.json'):
        if not (OUT / name).exists(): shutil.copy2(Path(__file__).resolve().parents[1] / name, OUT / name)
    main()
