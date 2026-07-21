from __future__ import annotations

import json
import pickle
import tempfile
import unittest
from pathlib import Path

from false_convergence.chat import normalize_generated_output
from false_convergence.reporting import build_report


class ReportingTests(unittest.TestCase):
    def test_report_discloses_normalization_only_as_aggregates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graded = root / "grading" / "graded_runs"
            graded.mkdir(parents=True)
            outputs = {
                "proposer": "ANSWER: 4",
                "critic": "BLOCKERS: B  \nISSUES:  ",
                "judge": "DECISION: A  \nRATIONALE: correct",
            }
            round_record = {}
            for role, raw in outputs.items():
                normalized = normalize_generated_output(raw)
                round_record[role] = normalized.text
                round_record[f"{role}_raw"] = raw
                round_record[f"{role}_normalization"] = normalized.audit_metadata()
            record = {
                "record_schema_version": 3,
                "run_id": "run_0000",
                "outcome": "TC",
                "terminal_state": "CONVERGED",
                "rounds": [round_record],
            }
            with (graded / "run_0000.pkl").open("wb") as handle:
                pickle.dump(record, handle)

            report = build_report(root)
            totals = report["output_normalization"]["totals"]
            self.assertEqual(totals["outputs"], 3)
            self.assertEqual(totals["changed_outputs"], 2)
            self.assertEqual(totals["affected_lines"], 3)
            self.assertEqual(totals["removed_characters"], 6)
            serialized = json.dumps(report)
            self.assertNotIn("ANSWER: 4", serialized)
            self.assertNotIn("RATIONALE: correct", serialized)


if __name__ == "__main__":
    unittest.main()
