from __future__ import annotations

import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from false_convergence.audit import audit_collection, audit_pilot, merge_collection
from false_convergence.chat import normalize_generated_output
from false_convergence.manifest import (
    ManifestError,
    build_manifest,
    load_private_manifest,
    question_hash,
)
from false_convergence.sharding import ShardError, make_shard_plan, validate_shard_plan


class ManifestShardingAuditTests(unittest.TestCase):
    def test_manifest_is_deterministic_and_hash_checked(self):
        examples = [
            {"question": f"Question {i}?", "answer": str(i), "category": "Math"}
            for i in range(3)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            private = root / "private.jsonl"
            public = root / "public.jsonl"
            with mock.patch("false_convergence.manifest._load_hle", return_value=examples):
                result = build_manifest(
                    repo_id="cais/hle",
                    revision="a" * 40,
                    expected_items=3,
                    private_path=private,
                    public_path=public,
                    baseline_runs_dir=None,
                )
            self.assertEqual(result["items"], 3)
            rows = load_private_manifest(
                private, expected_items=3, expected_revision="a" * 40
            )
            self.assertEqual(rows[1]["question_sha256"], question_hash("Question 1?"))
            public_text = public.read_text()
            self.assertNotIn("Question 1?", public_text)
            self.assertNotIn('"gold"', public_text)

            rows[0]["question"] = "tampered"
            private.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaises(ManifestError):
                load_private_manifest(private)

    def test_baseline_mismatch_blocks_manifest(self):
        examples = [{"question": "Official", "answer": "x", "category": "Other"}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "runs"
            runs.mkdir()
            with (runs / "run_0000.pkl").open("wb") as handle:
                pickle.dump({"question": "Different"}, handle)
            with mock.patch("false_convergence.manifest._load_hle", return_value=examples):
                with self.assertRaises(ManifestError):
                    build_manifest(
                        repo_id="cais/hle",
                        revision="a" * 40,
                        expected_items=1,
                        private_path=root / "private.jsonl",
                        public_path=root / "public.jsonl",
                        baseline_runs_dir=runs,
                    )

    def test_shard_plan_covers_manifest_exactly_once(self):
        rows = [{"run_id": f"run_{i:04d}"} for i in range(10)]
        plan = make_shard_plan(rows, 3)
        self.assertEqual(plan["shard_count"], 4)
        self.assertEqual(plan["shards"][-1]["count"], 1)
        validate_shard_plan(plan, [row["run_id"] for row in rows])
        plan["shards"][0]["run_ids"].append("duplicate")
        with self.assertRaises(ShardError):
            validate_shard_plan(plan, [row["run_id"] for row in rows])

    def test_audit_and_merge_valid_collection(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "shards" / "shard-000"
            runs = shard / "runs"
            acts = shard / "acts"
            runs.mkdir(parents=True)
            acts.mkdir()
            record = {
                "record_schema_version": 3,
                "run_id": "run_0000",
                "terminal_state": "CONVERGED",
                "rounds": [{
                    "proposer": "ANSWER: x",
                    "critic": "BLOCKERS: B",
                    "judge": "DECISION: A",
                    "anchor_available": {
                        "proposer": True,
                        "critic": True,
                        "critic_prompt_end": True,
                        "judge": True,
                        "judge_prompt_end": True,
                    },
                }],
            }
            for role in ("proposer", "critic", "judge"):
                raw = record["rounds"][0][role] + "  "
                normalized = normalize_generated_output(raw)
                record["rounds"][0][role] = normalized.text
                record["rounds"][0][f"{role}_raw"] = normalized.raw_text
                record["rounds"][0][f"{role}_normalization"] = normalized.audit_metadata()
            with (runs / "run_0000.pkl").open("wb") as handle:
                pickle.dump(record, handle)
            for anchor in (
                "proposer",
                "critic",
                "critic_prompt_end",
                "judge",
                "judge_prompt_end",
            ):
                np.save(acts / f"run_0000_r0_{anchor}.npy", np.zeros((2, 3)))

            report = audit_collection(
                root,
                ["run_0000"],
                expected_layers=2,
                expected_width=3,
            )
            self.assertTrue(report["complete"])
            pilot = audit_pilot(
                root,
                ["run_0000"],
                minimum_format_compliance=1.0,
                expected_layers=2,
                expected_width=3,
                config_sha256="a" * 64,
                manifest_sha256="b" * 64,
            )
            self.assertTrue(pilot["passed"])
            self.assertEqual(pilot["config_sha256"], "a" * 64)
            self.assertEqual(pilot["manifest_sha256"], "b" * 64)
            self.assertEqual(pilot["roles"]["critic"]["compliance"], 1.0)
            self.assertTrue((root / "pilot_report.json").exists())
            merged = merge_collection(root, ["run_0000"])
            self.assertEqual(len(merged["runs"]), 1)
            self.assertTrue((root / "merged" / "runs" / "run_0000.pkl").exists())
            self.assertTrue((root / "merged" / "index.json").exists())

    def test_audit_rejects_normalization_drift_without_exposing_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "shards" / "shard-000" / "runs"
            runs.mkdir(parents=True)
            normalized = normalize_generated_output("ANSWER: 4  ")
            record = {
                "record_schema_version": 3,
                "run_id": "run_0000",
                "terminal_state": "CONVERGED",
                "rounds": [{
                    "proposer": "ANSWER: altered",
                    "proposer_raw": normalized.raw_text,
                    "proposer_normalization": normalized.audit_metadata(),
                }],
            }
            with (runs / "run_0000.pkl").open("wb") as handle:
                pickle.dump(record, handle)
            report = audit_collection(
                root,
                ["run_0000"],
                require_activations=False,
            )
            self.assertFalse(report["complete"])
            self.assertEqual(
                report["normalization_errors"][0]["reason"],
                "normalized text mismatch",
            )
            self.assertNotIn("ANSWER", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
