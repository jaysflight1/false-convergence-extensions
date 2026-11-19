import copy
import json
import tempfile
from pathlib import Path
import unittest
from src.replay.audit_record_integrity import sha, summarize, source_record_summary, jsonl


class RecordIntegrityTests(unittest.TestCase):
    def test_jsonl_keeps_unicode_separators_inside_text(self):
        value = {"synthetic": "first\u2028second\u2029third"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.jsonl"
            path.write_text(json.dumps(value, ensure_ascii=False) + "\n")
            self.assertEqual(jsonl(path), [value])

    def setUp(self):
        self.sources = [{"run_id": "synthetic-id", "original_proposer_input": "synthetic original", "intervention_round": 0}]
        self.manifests = [{"run_id": "synthetic-id", "condition": "corrected",
                           "original_proposer_input_sha256": sha("synthetic original"),
                           "counterfactual_proposer_input": "synthetic replacement",
                           "counterfactual_proposer_input_sha256": sha("synthetic replacement")}]
        self.runtime = [{"source_run_id": "synthetic-id", "condition": "corrected", "counterfactual_proposer_input": "synthetic replacement"}]
        self.results = [{"source_run_id": "synthetic-id", "condition": "corrected"}]

    def test_success_emits_only_aggregate_counts(self):
        result = summarize(self.sources, self.manifests, self.runtime, self.results)
        self.assertEqual(result["conditions"]["corrected"]["original_hash_matches"], 1)
        self.assertEqual(result["replay_result_coverage"]["manifest_keys_missing_results"], 0)
        for forbidden in ("synthetic original", "synthetic replacement", "synthetic-id"):
            self.assertNotIn(forbidden, json.dumps(result))

    def test_missing_runtime_and_missing_result_are_distinct(self):
        result = summarize(self.sources, self.manifests, [], self.results)
        self.assertEqual(result["runtime_input_coverage"]["unique_condition_keys"], 0)
        self.assertEqual(result["replay_result_coverage"]["keys_present_in_manifests"], 1)
        result = summarize(self.sources, self.manifests, self.runtime, [])
        self.assertEqual(result["replay_result_coverage"]["manifest_keys_missing_results"], 1)

    def test_conflicting_duplicate_is_not_counted_as_match(self):
        altered = dict(self.runtime[0], counterfactual_proposer_input="different")
        result = summarize(self.sources, self.manifests, self.runtime + [altered], self.results)
        self.assertEqual(result["runtime_input_coverage"]["exact_manifest_matches"], 0)
        self.assertEqual(result["runtime_input_coverage"]["conflicting_condition_keys"], 1)
        self.assertEqual(result["runtime_input_coverage"]["duplicate_rows"], 1)

    def test_hash_mismatch_is_visible(self):
        altered = copy.deepcopy(self.manifests)
        altered[0]["counterfactual_proposer_input"] = "changed"
        result = summarize(self.sources, altered, self.runtime, self.results)
        self.assertEqual(result["conditions"]["corrected"]["replacement_hash_matches"], 0)

    def test_duplicate_manifest_is_rejected(self):
        with self.assertRaises(ValueError):
            summarize(self.sources, self.manifests * 2, self.runtime, self.results)

    def test_original_source_comparison_reports_mismatches(self):
        record = {"run_id": "synthetic-id", "outcome": "FC", "rounds": [{"proposer": "synthetic original"}]}
        result = source_record_summary(self.sources, [record])
        self.assertTrue(all(value == 1 for value in result.values()))
        record["rounds"].append({"proposer": "changed"})
        result = source_record_summary(self.sources, [record])
        self.assertEqual(result["terminal_proposer_text_matches"], 0)
        self.assertEqual(result["intervention_round_matches"], 0)


if __name__ == "__main__":
    unittest.main()
