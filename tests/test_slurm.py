from __future__ import annotations

import unittest
from pathlib import Path

from false_convergence.slurm import SlurmError, build_submission_command


class SlurmTests(unittest.TestCase):
    def test_full_array_uses_two_gpu_profile_without_secrets(self):
        command = build_submission_command(
            lock_path=Path("experiment.lock.json"),
            shard_count=86,
            profile_name="2x80gb",
            max_concurrent=4,
            mode="full",
            partition="gpu",
            account="research",
        )
        rendered = " ".join(command)
        self.assertIn("--array=0-85%4", command)
        self.assertIn("--gpus-per-task=2", command)
        self.assertIn(f"--chdir={Path(__file__).resolve().parents[1]}", command)
        self.assertIn("--partition=gpu", command)
        self.assertIn("--account=research", command)
        self.assertIn("FC_REPO_ROOT=", rendered)
        self.assertNotIn("HF_TOKEN", rendered)
        self.assertNotIn("OPENAI_API_KEY", rendered)

    def test_pilot_submits_only_first_shard(self):
        command = build_submission_command(
            lock_path=Path("experiment.lock.json"),
            shard_count=86,
            profile_name="1xh200",
            max_concurrent=8,
            mode="pilot",
            partition=None,
            account=None,
        )
        self.assertIn("--array=0-0", command)
        self.assertIn("--gpus-per-task=1", command)

    def test_invalid_mode_and_concurrency_fail(self):
        with self.assertRaises(SlurmError):
            build_submission_command(
                lock_path=Path("x"), shard_count=1, profile_name="2x80gb",
                max_concurrent=0, mode="full", partition=None, account=None,
            )


if __name__ == "__main__":
    unittest.main()
