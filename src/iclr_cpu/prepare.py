"""Validate exact audited run inputs and freeze the temporal recovery list."""
import json
from collections import Counter
from pathlib import Path
from .recover import ROOT, WORK, SOURCE, digest, plain_load
from .archived import nested, temporal
from .splits import nested_splits


def main():
    audit_path = ROOT / "private_rebuttal_archive/gemma_grading_audit_full_evidence_20260728/restricted/full_bundle/graded_records.jsonl"
    assert digest(audit_path) == "f496e1e9f2ea721edf90246564e07c65aa732fa3ba440892adebb0fb5bcfec33"
    with audit_path.open() as f:
        audit = {r["run_id"]: r for line in f if (r := json.loads(line))}
    tree = {}
    for line in (WORK / "private/source-tree.txt").read_text().splitlines():
        left, path = line.split("\t", 1)
        tree[path] = left.split()[2]
    rows, outcomes, receipts, paths = [], Counter(), [], set()
    for p in sorted((SOURCE / "data/baseline/runs").glob("*.pkl")):
        r = plain_load(p)
        run_id = r["run_id"]
        outcome = r.get("outcome")
        sha = digest(p)
        if run_id in audit:
            a = audit[run_id]
            assert sha == a["source"]["pickle_sha256"], "Audited pickle hash mismatch"
            assert outcome == a["human_audit"]["final_outcome"], "Corrected label mismatch"
        else:
            assert outcome is None, "Graded source missing from approved audit"
        outcomes[str(outcome)] += 1
        receipts.append({"path": str(p.relative_to(SOURCE)), "sha256": sha, "git_blob_sha1": tree[str(p.relative_to(SOURCE))]})
        if outcome not in {"TC", "FC"}:
            continue
        final_round = len(r["rounds"]) - 1
        initial = f"data/baseline/acts/{run_id}_r0_proposer.npy"
        terminal_path = f"data/baseline/acts/{run_id}_r{final_round}_proposer.npy"
        assert initial in tree and terminal_path in tree, "Missing required activation path"
        rows.append({"run_id": run_id, "question_id": nested.question_id(r)[0], "label": int(outcome == "TC"),
                     "outcome": outcome, "final_round": final_round, "initial_path": initial,
                     "terminal_path": terminal_path, "metadata": temporal.extract_metadata(r)})
        paths.update([initial, terminal_path])
    sha = nested.sha256_json([[r["run_id"], r["question_id"], r["label"], r["final_round"]] for r in rows])
    reference = json.loads((ROOT / "results/iab_2026/gemma/fully_nested_round0_terminal/summary.json").read_text())
    assert sha == reference["cohort"]["cohort_sha256"], "Original cohort mismatch"
    import numpy as np
    splits = nested_splits(np.array([r["label"] for r in rows]), np.array([r["question_id"] for r in rows]))
    for split, old in zip(splits, reference["results"]["fold_metrics"], strict=True):
        assert len(split["test_idx"]) == old["n_test"]
        assert sum(rows[i]["label"] for i in split["test_idx"]) == old["n_test_tc"], "Fold class census mismatch"
    (WORK / "private/temporal_rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    (WORK / "private/temporal_paths.json").write_text(json.dumps(sorted(paths), indent=2) + "\n")
    (WORK / "private/temporal_git_blobs.json").write_text(json.dumps({p: tree[p] for p in sorted(paths)}, indent=2) + "\n")
    (WORK / "private/baseline_receipts.json").write_text(json.dumps(receipts, indent=2) + "\n")
    patterns = ["/.gitattributes", "/data/baseline/runs/", "/results/counterfactual/aggregate/terminal_graded_cbl_l47_analysis/", "/results/probing/cbl_l47/"]
    (WORK / "private/temporal_sparse_paths.txt").write_text("\n".join(patterns + ["/" + p for p in sorted(paths)]) + "\n")
    summary = {"audit_sha256": digest(audit_path), "audited_pickle_matches": len(audit),
               "all_records": len(receipts), "outcomes": dict(outcomes), "temporal_rows": len(rows),
               "temporal_cohort_sha256": sha, "required_unique_proposer_arrays": len(paths),
               "estimated_array_payload_bytes": len(paths) * (60 * 5376 * 2 + 128),
               "fold_class_counts_match_archived": True,
               "split_compatibility_status": "Explicit stable size ties reproduce archived outer census; numerical reproduction still required",
               "split_indices_sha256": nested.sha256_json([{k: v for k, v in s.items()} for s in splits])}
    temporal.atomic_write_json(ROOT / "experiments/iclr_2027_cpu_revision/data_recovery_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
