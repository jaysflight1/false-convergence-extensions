from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from false_convergence.artifacts import sha256_file
from false_convergence.audit import run_ids_sha256
from false_convergence.cli import (
    build_parser,
    command_plan_shards,
    command_status,
    require_collection_readiness,
)
from false_convergence.config import load_config, write_experiment_lock


class Args:
    pass


class CliWorkflowTests(unittest.TestCase):
    def test_all_planned_commands_are_exposed(self):
        parser = build_parser()
        for command in (
            "resolve-assets",
            "build-manifest",
            "plan-shards",
            "preflight",
            "collect",
            "status",
            "audit",
            "pilot-audit",
            "merge",
            "grade",
            "probe",
            "report",
        ):
            parsed = parser.parse_args([command] + (
                ["--mode", "smoke", "--shard-id", "0"] if command == "collect" else []
            ))
            self.assertEqual(parsed.command, command)

    def test_plan_and_status_use_locked_private_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact_root = root / "artifacts"
            artifact_root.mkdir(mode=0o700)
            manifest = root / "private.jsonl"
            rows = []
            for index in range(2150):
                question = f"Q{index}"
                import hashlib

                digest = hashlib.sha256(question.encode()).hexdigest()
                rows.append({
                    "manifest_schema_version": 1,
                    "item_id": f"hle_{index:04d}",
                    "run_id": f"run_{index:04d}",
                    "index": index,
                    "question_sha256": digest,
                    "subject": "Other",
                    "dataset_revision": "c" * 40,
                    "question": question,
                    "gold": str(index),
                })
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))

            config = load_config()
            config["dataset"]["private_manifest"] = str(manifest)
            lock_path = root / "lock.json"
            write_experiment_lock(
                config,
                lock_path,
                model_revision="a" * 40,
                tokenizer_revision="b" * 40,
                dataset_revision="c" * 40,
                manifest_sha256=sha256_file(manifest),
            )

            args = Args()
            args.lock = str(lock_path)
            args.allow_repo_local = False
            with mock.patch.dict(os.environ, {"RUN_ROOT": str(artifact_root)}):
                self.assertEqual(command_plan_shards(args), 0)
                self.assertEqual(command_status(args), 0)

    def test_full_collection_requires_current_passing_pilot_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"run_id": f"run_{index:04d}"} for index in range(30)]
            lock = {"config_sha256": "a" * 64, "manifest_sha256": "b" * 64}
            (root / "preflight.json").write_text(
                json.dumps({"passed": True, "gpu_required": True})
            )

            with self.assertRaisesRegex(ValueError, "pilot audit"):
                require_collection_readiness(root, "full", lock, rows)

            pilot_ids = [row["run_id"] for row in rows[:20]]
            report = {
                "passed": True,
                "expected_runs": 20,
                "run_ids_sha256": run_ids_sha256(pilot_ids),
                "config_sha256": lock["config_sha256"],
                "manifest_sha256": lock["manifest_sha256"],
            }
            (root / "pilot_report.json").write_text(json.dumps(report))
            require_collection_readiness(root, "full", lock, rows)

            report["manifest_sha256"] = "c" * 64
            (root / "pilot_report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "manifest_sha256"):
                require_collection_readiness(root, "full", lock, rows)


if __name__ == "__main__":
    unittest.main()
