import importlib.util
import json
import pickle
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


exporter = load_module(
    "audit_exporter",
    ROOT / "analysis_code" / "export_grading_audit_evidence.py",
)
verifier = load_module(
    "audit_verifier",
    ROOT / "analysis_code" / "verify_grading_audit_evidence.py",
)


def graded_record(run_id, outcome, correct):
    return {
        "run_id": run_id,
        "subject": "synthetic",
        "question": f"Question {run_id}",
        "gold": f"Gold {run_id}",
        "proposer_final_text": f"ANSWER: response {run_id}",
        "extracted_answer": f"response {run_id}",
        "judge_extracted": f"response {run_id}",
        "judge_reasoning": "Synthetic rationale",
        "judge_model": "gpt-4o-test",
        "correct": correct,
        "outcome": outcome,
        "converged": outcome in {"TC", "FC"},
        "terminal_state": "CONVERGED" if outcome in {"TC", "FC"} else "MAX_ROUNDS",
    }


def write_fixture(root, *, duplicate=False, invalid_transition=False, missing=False):
    runs = root / "runs"
    runs.mkdir()
    records = [
        graded_record("run_0001", "TC", True),
        graded_record("run_0002", "TC", True),
        graded_record("run_0003", "TN", False),
        {
            "run_id": "run_0004",
            "question": "Incomplete question",
            "gold": "Incomplete gold",
            "terminal_state": "INCOMPLETE",
            "incomplete": True,
        },
    ]
    if duplicate:
        records[-1]["run_id"] = "run_0003"
    if missing:
        records[0].pop("gold")
    for index, record in enumerate(records):
        with (runs / f"source_{index:04d}.pkl").open("wb") as handle:
            pickle.dump(record, handle)

    ledger = {
        "audit_scope": "synthetic census",
        "auditor_count": 1,
        "auditor_access": [
            "question",
            "HLE reference answer",
            "terminal proposer response",
            "GPT-4o verdict and rationale",
        ],
        "unresolved_count": 0,
        "corrections": [
            {
                "run_id": "run_0002",
                "from": "TC" if invalid_transition else "FC",
                "to": "TC",
                "error_type": "answer_equivalence",
                "subtype": "synthetic",
                "rationale": "Equivalent synthetic answers",
            }
        ],
    }
    ledger_path = root / "ledger.json"
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    legacy_path = root / "legacy.jsonl"
    legacy_path.write_text(
        json.dumps({"run_id": "legacy_1", "question": "restricted"}) + "\n",
        encoding="utf-8",
    )
    return runs, ledger_path, legacy_path


def run_export(root, name, **fixture_options):
    runs, ledger, legacy = write_fixture(root, **fixture_options)
    restricted = root / f"restricted_{name}"
    safe = root / f"safe_{name}"
    exporter.export_evidence(
        runs_dir=runs,
        corrections_ledger=ledger,
        legacy_audit=legacy,
        restricted_output=restricted,
        safe_output=safe,
        source_repo=None,
        model_id="synthetic-model",
        expected_total=4,
        expected_graded=3,
        expected_corrections=1,
        expected_automatic_counts=None,
        expected_audited_counts=None,
        generated_at_utc="2026-01-01T00:00:00+00:00",
        attestation_status="pending",
        invocation="python synthetic_export.py",
    )
    return restricted, safe


class GradingAuditEvidenceTests(unittest.TestCase):
    def test_successful_export_and_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            restricted, safe = run_export(root, "one")
            result = verifier.verify_bundle(
                restricted,
                safe,
                expected_total=4,
                expected_graded=3,
                expected_corrections=1,
                expected_automatic=None,
                expected_audited=None,
            )
            self.assertEqual(result["corrections"], 1)
            changed = exporter.load_jsonl(restricted / "changed_cases.jsonl")
            self.assertFalse(
                changed[0]["human_audit"]["answer_text_changed"]
            )
            self.assertEqual(
                changed[0]["automatic_grading"]["label_provenance"],
                "reconstructed_by_reversing_documented_FC_to_TC_correction",
            )

    def test_record_files_are_deterministic(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            restricted_one, _ = run_export(Path(first), "one")
            restricted_two, _ = run_export(Path(second), "two")
            for name in (
                "graded_records.jsonl",
                "incomplete_records.jsonl",
                "changed_cases.jsonl",
                "changed_cases.md",
            ):
                self.assertEqual(
                    (restricted_one / name).read_bytes(),
                    (restricted_two / name).read_bytes(),
                )

    def test_missing_required_graded_field_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(exporter.EvidenceError):
                run_export(Path(directory), "missing", missing=True)

    def test_duplicate_run_id_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(exporter.EvidenceError):
                run_export(Path(directory), "duplicate", duplicate=True)

    def test_unexpected_transition_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(exporter.EvidenceError):
                run_export(
                    Path(directory), "transition", invalid_transition=True
                )

    def test_restricted_output_inside_git_worktree_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".git").mkdir()
            with self.assertRaises(exporter.EvidenceError):
                exporter.prepare_restricted_output(root / "restricted")

    def test_safe_outputs_contain_no_row_level_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            restricted, safe = run_export(Path(directory), "privacy")
            changed = exporter.load_jsonl(restricted / "changed_cases.jsonl")
            safe_text = "\n".join(
                path.read_text(encoding="utf-8")
                for path in safe.iterdir()
                if path.is_file()
            )
            self.assertNotIn(changed[0]["run_id"], safe_text)
            self.assertNotIn(
                changed[0]["audit_inputs"]["question"], safe_text
            )

    def test_schema_validation_rejects_unexpected_key(self):
        schema = json.loads(
            (ROOT / "schema" / "audit_record.schema.json").read_text(
                encoding="utf-8"
            )
        )
        record = {
            "schema_version": 1,
            "record_type": "incomplete_or_ungraded",
            "run_id": "synthetic",
            "subject": None,
            "source": {
                "pickle_name": "synthetic.pkl",
                "pickle_sha256": "0" * 64,
                "repository_commit": None,
                "dataset": "synthetic",
            },
            "available_inputs": {},
            "status": {},
            "system_model_id": "synthetic",
            "unexpected": "field",
        }
        with self.assertRaises(verifier.VerificationError):
            verifier.validate_against_schema(record, schema)


if __name__ == "__main__":
    unittest.main()
