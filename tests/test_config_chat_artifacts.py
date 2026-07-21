from __future__ import annotations

import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from false_convergence.artifacts import (
    atomic_copy,
    atomic_pickle_dump,
    atomic_write_json,
    sha256_file,
)
from false_convergence.chat import (
    OUTPUT_NORMALIZATION_METHOD,
    normalize_generated_output,
    render_chat_prompt,
    validate_role_output,
)
from false_convergence.config import (
    ConfigError,
    artifact_root,
    config_hash,
    load_config,
    load_experiment_lock,
    validate_config,
    write_experiment_lock,
)


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return "rendered"


class ConfigChatArtifactTests(unittest.TestCase):
    def test_renderer_always_uses_hard_non_thinking_switch(self):
        tokenizer = FakeTokenizer()
        rendered = render_chat_prompt(tokenizer, [{"role": "user", "content": "x"}])
        self.assertEqual(rendered, "rendered")
        kwargs = tokenizer.calls[0][1]
        self.assertIs(kwargs["enable_thinking"], False)
        self.assertIs(kwargs["add_generation_prompt"], True)
        self.assertIs(kwargs["tokenize"], False)

    def test_role_validation_is_strict_and_rejects_thinking(self):
        self.assertTrue(validate_role_output("proposer", "ANSWER: 4\nReason").valid)
        self.assertTrue(validate_role_output("critic", "BLOCKERS: A\nISSUES:").valid)
        self.assertTrue(validate_role_output("judge", "DECISION: B\nRATIONALE: x").valid)
        self.assertFalse(validate_role_output("judge", "preamble\nDECISION: A").valid)
        result = validate_role_output("proposer", "<think>x</think>\nANSWER: 4")
        self.assertFalse(result.valid)
        self.assertTrue(result.thinking_tag_detected)

    def test_output_normalization_is_narrow_auditable_and_idempotent(self):
        raw = "BLOCKERS: A  \r\nISSUES:\t\n  internal  spacing\u00a0\nfinal\t"
        result = normalize_generated_output(raw)
        self.assertEqual(
            result.text,
            "BLOCKERS: A\r\nISSUES:\n  internal  spacing\u00a0\nfinal",
        )
        self.assertEqual(result.raw_text, raw)
        self.assertTrue(result.changed)
        self.assertEqual(result.affected_lines, 3)
        self.assertEqual(result.removed_characters, 4)
        self.assertNotEqual(result.raw_sha256, result.normalized_sha256)
        metadata = result.audit_metadata()
        self.assertEqual(metadata["method"], OUTPUT_NORMALIZATION_METHOD)
        second = normalize_generated_output(result.text)
        self.assertFalse(second.changed)
        self.assertEqual(second.text, result.text)

    def test_output_normalization_preserves_semantic_and_unicode_whitespace(self):
        raw = " ANSWER: two  words\u00a0\n\n"
        result = normalize_generated_output(raw)
        self.assertEqual(result.text, raw)
        self.assertFalse(result.changed)

    def test_confirmatory_config_invariants(self):
        config = load_config()
        validate_config(config, require_revisions=False)
        original_hash = config_hash(config)
        config["model"]["enable_thinking"] = True
        with self.assertRaises(ConfigError):
            validate_config(config, require_revisions=False)
        config["model"]["enable_thinking"] = False
        self.assertEqual(config_hash(config), original_hash)

    def test_lock_is_hashed_and_does_not_mutate_source_config(self):
        config = load_config()
        self.assertEqual(config["model"]["revision"], "")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiment.lock.json"
            write_experiment_lock(
                config,
                path,
                model_revision="a" * 40,
                tokenizer_revision="b" * 40,
                dataset_revision="c" * 40,
                manifest_sha256="d" * 64,
            )
            loaded = load_experiment_lock(path)
            self.assertEqual(loaded["manifest_sha256"], "d" * 64)
        self.assertEqual(config["model"]["revision"], "")

    def test_artifact_root_rejects_repo_local_full_run(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ConfigError):
                artifact_root(allow_repo_local=False)

    def test_atomic_json_and_pickle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_path = root / "x.json"
            pkl_path = root / "x.pkl"
            atomic_write_json(json_path, {"b": 2, "a": 1})
            atomic_pickle_dump(pkl_path, {"safe": True})
            copied = root / "copied.json"
            atomic_copy(json_path, copied)
            self.assertEqual(json.loads(json_path.read_text()), {"a": 1, "b": 2})
            with pkl_path.open("rb") as handle:
                self.assertEqual(pickle.load(handle), {"safe": True})
            self.assertEqual(len(sha256_file(json_path)), 64)
            self.assertEqual(copied.read_bytes(), json_path.read_bytes())
            self.assertFalse(any(root.glob(".*.tmp")))


if __name__ == "__main__":
    unittest.main()
