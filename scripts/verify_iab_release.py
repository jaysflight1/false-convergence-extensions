"""Offline checks for the camera-ready artifact; Python standard library only."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.verify_iclr_release import verify as verify_historical

IGNORED_PARTS = {".git", "__pycache__", ".pytest_cache", ".venv"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release_files(root):
    return {str(path.relative_to(root)): path for path in root.rglob("*")
            if path.is_file() and not any(part in IGNORED_PARTS for part in path.relative_to(root).parts)
            and path.name != ".DS_Store" and path.relative_to(root).as_posix() != "FILE_MANIFEST.json"}


def verify_inventory(root):
    manifest = json.loads((root / "FILE_MANIFEST.json").read_text())
    listed = {}
    for entry in manifest["files"]:
        name = entry["path"]
        rel = PurePosixPath(name)
        require(not rel.is_absolute() and ".." not in rel.parts and "\\" not in name,
                "Unsafe manifest path")
        require(name not in listed, "Duplicate manifest path")
        listed[name] = entry
    actual = release_files(root)
    require(set(listed) == set(actual), "File inventory mismatch; validate a clean release copy")
    for name, path in actual.items():
        require(not path.is_symlink(), "Symlinks are not part of this release")
        require(sha(path) == listed[name]["sha256"], "File checksum mismatch: " + name)
        require(path.stat().st_size == listed[name]["bytes"], "File size mismatch: " + name)
    return manifest


def verify(root=ROOT):
    manifest = verify_inventory(root)
    prior = verify_historical(root)
    registry = json.loads((root / "results/iab_2026_camera_ready/claim_registry.json").read_text())
    for claim in registry["claims"]:
        for field in ("code", "result"):
            require(sha(root / claim[field + "_path"]) == claim[field + "_sha256"],
                    "Current result index checksum mismatch")
    subgroup = json.loads((root / "results/aamas_2027/unchanged_answer/aggregate_results_single_line.json").read_text())
    require((subgroup["n"], subgroup["TC"], subgroup["FC"]) == (412, 42, 370), "Subgroup census mismatch")
    rows = subgroup["results"]["folds"]
    require(len(rows) == 5 and sum(row["n"] for row in rows) == 412, "Subgroup folds mismatch")
    for field in ("initial", "terminal", "delta"):
        expected = sum(row[field + "_auroc"] for row in rows) / 5
        require(math.isclose(expected, subgroup["results"]["mean_fold_" + field + "_auroc"], abs_tol=1e-12),
                "Subgroup aggregate arithmetic mismatch")
    require(sum(row["delta_auroc"] < 0 for row in rows) == 2, "All subgroup folds must remain represented")
    transformations = json.loads((root / "results/aamas_2027/PUBLICATION_TRANSFORMATIONS.json").read_text())
    for record in transformations["files"]:
        require(sha(root / "results/aamas_2027" / record["release_path"]) == record["release_sha256"],
                "Subgroup publication provenance mismatch")
    integrity = json.loads((root / "results/iab_2026_camera_ready/record_integrity/summary.json").read_text())
    counts = integrity["record_integrity"]
    require(integrity["preparation_manifest_files"] == 7, "Manifest-file count mismatch")
    require((counts["source_count"], counts["manifest_rows"]) == (1235, 3705), "Source coverage mismatch")
    for values in counts["conditions"].values():
        require(values["n"] == values["original_hash_matches"] == values["replacement_hash_matches"] == 1235,
                "Prepared-input hash count mismatch")
    runtime = counts["runtime_input_coverage"]
    require(runtime["unique_condition_keys"] == runtime["exact_manifest_matches"] == 2256, "Runtime coverage mismatch")
    require(runtime["saved_rows"] - runtime["duplicate_rows"] == 2256, "Runtime duplicate count mismatch")
    require(runtime["conflicting_condition_keys"] == runtime["keys_not_in_manifests"] == 0, "Runtime conflicts present")
    require(counts["manifest_rows"] - runtime["unique_condition_keys"] == 1449, "Missing runtime coverage mismatch")
    require(all(value == 1235 for value in integrity["source_record_consistency"].values()), "Original-record consistency mismatch")
    receipt = json.loads((root / "results/iab_2026_camera_ready/record_integrity/REPRODUCTION_CHECK.json").read_text())
    require(sha(root / "results/iab_2026_camera_ready/record_integrity/summary.json") == receipt["release_aggregate_sha256"], "Record receipt mismatch")
    return {"status": "passed", "files": len(manifest["files"]), "current_claims": len(registry["claims"]),
            "historical_claims_checked": prior["claims"],
            "scope": "Offline file integrity, aggregate arithmetic, coverage, and content-free grading consistency; no model calls or independent semantic grading."}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
