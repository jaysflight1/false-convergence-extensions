"""End-to-end command line interface for the Qwen3/HLE replication."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .artifacts import atomic_copy, atomic_write_json, sha256_file
from .audit import audit_collection, audit_pilot, merge_collection, run_ids_sha256
from .config import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    experiment_root,
    load_config,
    load_experiment_lock,
    write_experiment_lock,
)
from .manifest import build_manifest, load_private_manifest
from .preflight import run_preflight
from .reporting import build_report
from .sharding import load_shard_plan, write_shard_plan
from .slurm import build_submission_command, submit


DEFAULT_LOCK = REPO_ROOT / "experiment.lock.json"


def _resolve_repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _config_from_lock(path: Path) -> tuple[dict, dict]:
    lock = load_experiment_lock(path)
    return lock, lock["config"]


def command_resolve_assets(args) -> int:
    from huggingface_hub import HfApi

    config = load_config(args.config)
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    model_revision = api.model_info(config["model"]["model_id"]).sha
    dataset_revision = api.dataset_info(config["dataset"]["repo_id"]).sha
    payload = write_experiment_lock(
        config,
        args.lock,
        model_revision=model_revision,
        tokenizer_revision=model_revision,
        dataset_revision=dataset_revision,
    )
    print(json.dumps({"lock": str(Path(args.lock).resolve()), "config_sha256": payload["config_sha256"]}, indent=2))
    return 0


def command_build_manifest(args) -> int:
    lock, config = _config_from_lock(Path(args.lock))
    private_path = _resolve_repo_path(config["dataset"]["private_manifest"])
    public_path = _resolve_repo_path(config["dataset"]["public_manifest"])
    result = build_manifest(
        repo_id=config["dataset"]["repo_id"],
        revision=config["dataset"]["revision"],
        expected_items=int(config["dataset"]["expected_items"]),
        private_path=private_path,
        public_path=public_path,
        baseline_runs_dir=Path(args.baseline_runs_dir).resolve() if args.baseline_runs_dir else None,
    )
    lock["manifest_sha256"] = result["private_manifest_sha256"]
    atomic_write_json(Path(args.lock), lock)
    print(json.dumps(result, indent=2))
    return 0


def _manifest_and_root(lock_path: Path, allow_repo_local: bool):
    lock, config = _config_from_lock(lock_path)
    manifest = _resolve_repo_path(config["dataset"]["private_manifest"])
    if lock.get("manifest_sha256") != sha256_file(manifest):
        raise ValueError("private manifest hash does not match experiment lock")
    rows = load_private_manifest(
        manifest,
        expected_items=int(config["dataset"]["expected_items"]),
        expected_revision=config["dataset"]["revision"],
    )
    root = experiment_root(config, allow_repo_local=allow_repo_local)
    return lock, config, manifest, rows, root


def command_plan_shards(args) -> int:
    _, config, _, rows, root = _manifest_and_root(Path(args.lock), args.allow_repo_local)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    plan = write_shard_plan(
        root / "shard_plan.json", rows, int(config["collection"]["shard_size"])
    )
    print(json.dumps({"root": str(root), "shards": plan["shard_count"]}, indent=2))
    return 0


def command_preflight(args) -> int:
    _, config = _config_from_lock(Path(args.lock))
    report = run_preflight(
        config,
        allow_repo_local=args.allow_repo_local,
        require_gpu=args.gpu,
    )
    try:
        root = experiment_root(config, allow_repo_local=args.allow_repo_local)
        atomic_write_json(root / "preflight.json", report)
    except Exception:
        pass
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 2


def require_collection_readiness(
    root: Path,
    mode: str,
    lock: dict,
    rows: list[dict],
) -> None:
    """Refuse scientific collection unless prerequisite evidence is current."""
    if mode not in {"pilot", "full"}:
        return
    preflight_path = root / "preflight.json"
    if not preflight_path.exists():
        raise ValueError("GPU preflight has not been recorded")
    preflight = json.loads(preflight_path.read_text())
    if not preflight.get("passed") or not preflight.get("gpu_required"):
        raise ValueError("a passing GPU preflight is required before pilot/full collection")
    if mode != "full":
        return

    pilot_path = root / "pilot_report.json"
    if not pilot_path.exists():
        raise ValueError("a passing pilot audit is required before full collection")
    pilot = json.loads(pilot_path.read_text())
    pilot_run_ids = [row["run_id"] for row in rows[:20]]
    expected_evidence = {
        "passed": True,
        "expected_runs": len(pilot_run_ids),
        "run_ids_sha256": run_ids_sha256(pilot_run_ids),
        "config_sha256": lock["config_sha256"],
        "manifest_sha256": lock["manifest_sha256"],
    }
    mismatched = [
        key for key, value in expected_evidence.items() if pilot.get(key) != value
    ]
    if mismatched:
        raise ValueError(
            "pilot audit is missing, failed, or stale for: " + ", ".join(mismatched)
        )


def command_collect(args) -> int:
    lock, config, manifest, rows, root = _manifest_and_root(
        Path(args.lock), args.allow_repo_local
    )
    require_collection_readiness(root, args.mode, lock, rows)
    plan = load_shard_plan(root / "shard_plan.json")
    shard = plan["shards"][args.shard_id]
    end = shard["end"]
    if args.mode in {"smoke", "pilot"}:
        end = min(end, shard["start"] + args.limit)
    if args.mode == "smoke":
        out = root / "smoke" / f"shard-{args.shard_id:03d}"
    else:
        out = root / "shards" / f"shard-{args.shard_id:03d}"
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    command = [
        sys.executable,
        str(REPO_ROOT / "src" / "collection" / "run.py"),
        "--out", str(out),
        "--n", str(config["dataset"]["expected_items"]),
        "--start", str(shard["start"]),
        "--end", str(end),
        "--model", config["model"]["model_id"],
        "--model-revision", config["model"]["revision"],
        "--tokenizer-revision", config["model"]["tokenizer_revision"],
        "--manifest", str(manifest),
        "--dataset-revision", config["dataset"]["revision"],
        "--config-sha256", lock["config_sha256"],
        "--manifest-sha256", lock["manifest_sha256"],
    ]
    if args.mode == "smoke":
        command.append("--smoke-test")
    env = dict(os.environ)
    source_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = source_path + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(command, env=env, check=False)
    done = {
        "shard_id": args.shard_id,
        "mode": args.mode,
        "exit_code": completed.returncode,
        "config_sha256": lock["config_sha256"],
        "manifest_sha256": lock["manifest_sha256"],
    }
    atomic_write_json(out / "done.json", done)
    return completed.returncode


def command_status(args) -> int:
    _, _, _, rows, root = _manifest_and_root(Path(args.lock), args.allow_repo_local)
    run_files = list((root / "shards").glob("shard-*/runs/run_*.pkl"))
    done_files = list((root / "shards").glob("shard-*/done.json"))
    done_records = [json.loads(path.read_text()) for path in done_files]
    payload = {
        "expected_runs": len(rows),
        "collected_runs": len(run_files),
        "successful_shards": sum(
            record.get("exit_code") == 0 for record in done_records
        ),
        "failed_shards": sorted(
            record.get("shard_id")
            for record in done_records
            if record.get("exit_code") != 0
        ),
    }
    print(json.dumps(payload, indent=2))
    return 0


def command_audit(args) -> int:
    _, _, _, rows, root = _manifest_and_root(Path(args.lock), args.allow_repo_local)
    report = audit_collection(root, [row["run_id"] for row in rows])
    print(json.dumps(report, indent=2))
    return 0 if report["complete"] else 2


def command_pilot_audit(args) -> int:
    lock, _, _, rows, root = _manifest_and_root(Path(args.lock), args.allow_repo_local)
    expected_run_ids = [row["run_id"] for row in rows[: args.limit]]
    report = audit_pilot(
        root,
        expected_run_ids,
        config_sha256=lock["config_sha256"],
        manifest_sha256=lock["manifest_sha256"],
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 2


def command_merge(args) -> int:
    _, _, _, rows, root = _manifest_and_root(Path(args.lock), args.allow_repo_local)
    report = audit_collection(root, [row["run_id"] for row in rows])
    if not report["complete"]:
        raise ValueError("collection audit is incomplete; merge refused")
    merged = merge_collection(root, [row["run_id"] for row in rows])
    print(json.dumps({"merged_runs": len(merged["runs"])}, indent=2))
    return 0


def command_grade(args) -> int:
    lock, config, _, _, root = _manifest_and_root(Path(args.lock), args.allow_repo_local)
    raw_runs = root / "merged" / "runs"
    graded_runs = root / "grading" / "graded_runs"
    graded_runs.mkdir(parents=True, exist_ok=True, mode=0o700)
    checksums = {}
    for source in sorted(raw_runs.glob("run_*.pkl")):
        checksums[source.name] = sha256_file(source)
        destination = graded_runs / source.name
        if not destination.exists():
            atomic_copy(source, destination)
    atomic_write_json(root / "grading" / "raw_checksums.json", checksums)
    command = [
        sys.executable,
        str(REPO_ROOT / "src" / "grading" / "grade_hle.py"),
        "--runs_dir", str(graded_runs),
        "--model", config["grading"]["model"],
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(command, env=env, check=False)
    for source in sorted(raw_runs.glob("run_*.pkl")):
        if sha256_file(source) != checksums[source.name]:
            raise RuntimeError(f"raw run mutated during grading: {source.name}")
    return completed.returncode


def command_probe(args) -> int:
    _, _, _, _, root = _manifest_and_root(Path(args.lock), args.allow_repo_local)
    import pickle
    from collections import Counter

    outcomes = Counter()
    for path in (root / "grading" / "graded_runs").glob("run_*.pkl"):
        with path.open("rb") as handle:
            outcome = pickle.load(handle).get("outcome")
        if outcome:
            outcomes[outcome] += 1
    if outcomes["TC"] < 10 or outcomes["FC"] < 10:
        diagnostic = {
            "status": "insufficient_classes",
            "TC": outcomes["TC"],
            "FC": outcomes["FC"],
            "minimum_each": 10,
        }
        atomic_write_json(root / "probing" / "probe_not_run.json", diagnostic)
        print(json.dumps(diagnostic, indent=2))
        return 2
    command = [
        sys.executable,
        str(REPO_ROOT / "src" / "probing" / "probe_hle.py"),
        "--runs_dir", str(root / "grading" / "graded_runs"),
        "--acts_dir", str(root / "merged" / "acts"),
        "--save_dir", str(root / "probing"),
        "--skip_legacy",
        "--n_jobs", str(args.n_jobs),
    ]
    completed = subprocess.run(command, check=False)
    if completed.returncode == 0:
        summary_path = root / "probing" / "probe_tc_vs_fc_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())

            def annotate(value):
                if isinstance(value, dict):
                    result = {key: annotate(item) for key, item in value.items()}
                    layer = value.get("layer")
                    if isinstance(layer, int):
                        result["normalized_layer_depth"] = layer / 63.0
                    return result
                if isinstance(value, list):
                    return [annotate(item) for item in value]
                return value

            atomic_write_json(
                root / "probing" / "probe_tc_vs_fc_summary_qwen.json",
                annotate(summary),
            )
    return completed.returncode


def command_report(args) -> int:
    _, _, _, _, root = _manifest_and_root(Path(args.lock), args.allow_repo_local)
    report = build_report(root)
    print(json.dumps({"report": str(root / "reports"), "outcomes": report["outcomes"]}, indent=2))
    return 0


def command_submit_slurm(args) -> int:
    _, _, _, _, root = _manifest_and_root(Path(args.lock), args.allow_repo_local)
    plan = load_shard_plan(root / "shard_plan.json")
    command = build_submission_command(
        lock_path=Path(args.lock),
        shard_count=int(plan["shard_count"]),
        profile_name=args.profile,
        max_concurrent=args.max_concurrent,
        mode=args.mode,
        partition=args.partition,
        account=args.account,
    )
    return submit(command, dry_run=args.dry_run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", default=str(DEFAULT_LOCK))
    parser.add_argument("--allow-repo-local", action="store_true", help="development/smoke only")
    subparsers = parser.add_subparsers(dest="command", required=True)

    resolve = subparsers.add_parser("resolve-assets")
    resolve.add_argument("--config", default=str(DEFAULT_CONFIG))
    resolve.set_defaults(func=command_resolve_assets)

    manifest = subparsers.add_parser("build-manifest")
    manifest.add_argument("--baseline-runs-dir")
    manifest.set_defaults(func=command_build_manifest)

    subparsers.add_parser("plan-shards").set_defaults(func=command_plan_shards)
    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--gpu", action="store_true")
    preflight.set_defaults(func=command_preflight)

    collect = subparsers.add_parser("collect")
    collect.add_argument("--mode", choices=("smoke", "pilot", "full"), required=True)
    collect.add_argument("--shard-id", type=int, required=True)
    collect.add_argument("--limit", type=int, default=20,
                         help="maximum items for smoke/pilot; ignored for full")
    collect.set_defaults(func=command_collect)

    subparsers.add_parser("status").set_defaults(func=command_status)
    subparsers.add_parser("audit").set_defaults(func=command_audit)
    pilot_audit = subparsers.add_parser("pilot-audit")
    pilot_audit.add_argument("--limit", type=int, default=20)
    pilot_audit.set_defaults(func=command_pilot_audit)
    subparsers.add_parser("merge").set_defaults(func=command_merge)
    subparsers.add_parser("grade").set_defaults(func=command_grade)
    probe = subparsers.add_parser("probe")
    probe.add_argument("--n-jobs", type=int, default=16)
    probe.set_defaults(func=command_probe)
    subparsers.add_parser("report").set_defaults(func=command_report)
    slurm = subparsers.add_parser("submit-slurm")
    slurm.add_argument("--profile", choices=("2x80gb", "1xh200"), default="2x80gb")
    slurm.add_argument("--max-concurrent", type=int, default=4)
    slurm.add_argument("--mode", choices=("pilot", "full"), required=True)
    slurm.add_argument("--partition")
    slurm.add_argument("--account")
    slurm.add_argument("--dry-run", action="store_true")
    slurm.set_defaults(func=command_submit_slurm)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
