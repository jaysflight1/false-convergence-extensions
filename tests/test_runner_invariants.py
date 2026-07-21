from __future__ import annotations

import unittest
from pathlib import Path


RUNNER = Path(__file__).resolve().parents[1] / "src" / "collection" / "run.py"


class RunnerInvariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = RUNNER.read_text()

    def test_all_chat_rendering_is_centralized(self):
        self.assertNotIn("tokenizer.apply_chat_template", self.source)
        self.assertEqual(self.source.count("render_chat_prompt(tokenizer"), 3)

    def test_qwen_is_locked_to_safe_loading_and_bf16(self):
        self.assertIn('default="Qwen/Qwen3-32B"', self.source)
        self.assertNotIn("trust_remote_code=True", self.source)
        self.assertIn('choices=["bf16"]', self.source)
        self.assertIn('ap.add_argument("--model-revision", required=True', self.source)
        self.assertIn('_transformers.__version__ != "5.6.2"', self.source)
        self.assertIn('torch.__version__.split("+")[0] != "2.11.0"', self.source)
        self.assertIn('str(torch.version.cuda) != "13.0"', self.source)
        self.assertIn('"cuda_version": torch.version.cuda', self.source)
        self.assertIn('"slurm_job_id": os.environ.get("SLURM_JOB_ID")', self.source)
        self.assertIn('"container_sha256": os.environ.get("FC_CONTAINER_SHA256")', self.source)

    def test_outputs_use_atomic_writers(self):
        self.assertNotIn("np.save(", self.source)
        self.assertNotIn("pickle.dump(", self.source)
        self.assertNotIn("json.dump(", self.source)
        self.assertIn("atomic_save_npy(", self.source)
        self.assertIn("atomic_pickle_dump(", self.source)

    def test_scheduler_logs_do_not_print_question_text(self):
        self.assertNotIn("ex['question'][:80]", self.source)

    def test_qwen_turn_terminator_is_considered(self):
        self.assertIn('"<|im_end|>"', self.source)

    def test_role_outputs_are_normalized_with_raw_evidence_retained(self):
        self.assertEqual(self.source.count("normalize_generated_output("), 3)
        for raw_field in ("proposer_raw", "critic_raw", "judge_raw"):
            self.assertIn(f'"{raw_field}"', self.source)
        for audit_field in (
            "proposer_normalization",
            "critic_normalization",
            "judge_normalization",
        ):
            self.assertIn(f'"{audit_field}"', self.source)
        self.assertIn('"record_schema_version": 3', self.source)
        self.assertIn('"raw_outputs_retained": True', self.source)
        self.assertIn('current_proposal=p_output.raw_text', self.source)
        self.assertIn('previous_proposal = p_output.raw_text', self.source)
        self.assertIn(
            'render_critic_context(c_output.raw_text, critic_issues, critic_blockers_label)',
            self.source,
        )
        self.assertIn('"normalized_outputs_used_for_validation_and_parsing": True', self.source)
        self.assertIn('"raw_outputs_used_for_role_context": True', self.source)


if __name__ == "__main__":
    unittest.main()
