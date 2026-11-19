"""Synthetic tests: no benchmark content, private identifiers, or author data."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import export_content_free_audit as audit


def fixture():
    records, ledger, changed, mapping = [], {"corrections": []}, [], {}
    subtypes = list(audit.RATIONALES)
    serial = 0
    for outcome, count in audit.AUTOMATIC_COUNTS.items():
        for i in range(count):
            source_id = "synthetic_private_identifier_" + str(serial)
            is_correction = outcome == "FC" and i < 6
            subtype = subtypes[i] if is_correction else None
            category = audit.RATIONALES[subtype][0] if is_correction else None
            record = {
                "run_id": source_id,
                "audit_inputs": {"question": "SYNTHETIC_PRIVATE_QUESTION_SENTINEL",
                                 "hle_gold_answer": "SYNTHETIC_PRIVATE_ANSWER_SENTINEL"},
                "subject": "SYNTHETIC_PRIVATE_SUBJECT_SENTINEL",
                "source": {"repository": "SYNTHETIC_PRIVATE_REPOSITORY_SENTINEL"},
                "automatic_grading": {
                    "outcome": outcome,
                    "label_provenance": "reconstructed_by_reversing_documented_FC_to_TC_correction" if is_correction else "preserved_in_current_source_pickle",
                    "judge_reasoning": "SYNTHETIC_PRIVATE_REASONING_SENTINEL"},
                "human_audit": {
                    "final_outcome": "TC" if is_correction else outcome,
                    "decision": "correct" if is_correction else "agree", "error_type": category,
                    "subtype": subtype,
                    "decision_provenance": "documented_correction_ledger" if is_correction else "reconstructed_from_declared_census_and_complete_correction_set",
                    "rationale": "SYNTHETIC_PRIVATE_RAW_RATIONALE_SENTINEL"},
            }
            records.append(record)
            # Test-only stable IDs; production uses independent cryptographic randomness.
            mapping[source_id] = "audit_" + hashlib.sha256(str(serial).encode()).hexdigest()[:24]
            if is_correction:
                changed.append(copy.deepcopy(record))
                ledger["corrections"].append({"run_id": source_id, "from": "FC", "to": "TC",
                                               "error_type": category, "subtype": subtype,
                                               "rationale": "SYNTHETIC_PRIVATE_RAW_RATIONALE_SENTINEL"})
            serial += 1
    return records, ledger, changed, mapping


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.records, self.ledger, self.changed, self.mapping = fixture()
        self.rows, self.summaries = audit.build_rows(self.records, self.ledger, self.changed, self.mapping)

    def test_complete_coverage_and_private_to_public_mapping(self):
        self.assertEqual(len(self.rows), 2115)
        self.assertEqual(len(self.summaries), 6)
        by_id = {row["audit_row_id"]: row for row in self.rows}
        for private in self.records:
            public = by_id[self.mapping[private["run_id"]]]
            self.assertEqual(public["final_outcome"], private["human_audit"]["final_outcome"])
            self.assertEqual(public["automatic_outcome"], private["automatic_grading"]["outcome"])

    def test_private_content_and_ids_never_projected(self):
        text = json.dumps([self.rows, self.summaries])
        self.assertNotIn("SYNTHETIC_PRIVATE_", text)
        self.assertNotIn("synthetic_private_identifier", text)
        self.assertNotIn("run_id", text)
        self.assertNotIn("subject", text)

    def test_rows_are_not_in_input_order(self):
        self.assertNotEqual([self.mapping[x["run_id"]] for x in self.records],
                            [x["audit_row_id"] for x in self.rows])

    def test_reject_extra_census_field(self):
        self.rows[0]["question"] = "synthetic"
        with self.assertRaises(ValueError):
            audit.validate_rows(self.rows, self.summaries)

    def test_reject_extra_correction_field(self):
        self.summaries[0]["run_id"] = "synthetic"
        with self.assertRaises(ValueError):
            audit.validate_rows(self.rows, self.summaries)

    def test_reject_unapproved_rationale_even_without_extra_fields(self):
        self.summaries[0]["rationale_summary"] += " Private answer excerpt."
        with self.assertRaises(ValueError):
            audit.validate_rows(self.rows, self.summaries)

    def test_reject_broken_correction_link(self):
        self.summaries[0]["audit_row_id"] = self.summaries[1]["audit_row_id"]
        with self.assertRaises(ValueError):
            audit.validate_rows(self.rows, self.summaries)

    def test_reject_falsely_preserved_source_label(self):
        next(x for x in self.rows if x["audit_decision"] == "corrected")["automatic_label_provenance"] = "preserved_source_label"
        with self.assertRaises(ValueError):
            audit.validate_rows(self.rows, self.summaries)

    def test_reject_falsely_documented_individual_human_decision(self):
        next(x for x in self.rows if x["audit_decision"] == "retained")["human_decision_provenance"] = "documented_correction_ledger"
        with self.assertRaises(ValueError):
            audit.validate_rows(self.rows, self.summaries)

    def test_reject_incomplete_census(self):
        with self.assertRaises(ValueError):
            audit.build_rows(self.records[:-1], self.ledger, self.changed, self.mapping)

    def test_reject_mapping_duplicate(self):
        keys = list(self.mapping)
        self.mapping[keys[0]] = self.mapping[keys[1]]
        with self.assertRaises(ValueError):
            audit.build_rows(self.records, self.ledger, self.changed, self.mapping)

    def test_reject_changed_record_not_matching_census(self):
        self.changed[0]["human_audit"]["final_outcome"] = "FC"
        with self.assertRaises(ValueError):
            audit.build_rows(self.records, self.ledger, self.changed, self.mapping)

    def test_unicode_line_separator_inside_json_string(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            path.write_text('{"text":"a\u2028b"}\n')
            self.assertEqual(audit.read_jsonl(path), [{"text": "a\u2028b"}])

    def make_private_fixture(self, directory):
        root = directory / "restricted"
        bundle = root / "full_bundle"
        bundle.mkdir(parents=True)
        for name, data in [("graded_records.jsonl", self.records), ("changed_cases.jsonl", self.changed),
                           ("incomplete_records.jsonl", [{"run_id": "incomplete_" + str(i)} for i in range(30)])]:
            (bundle / name).write_text("".join(json.dumps(row) + "\n" for row in data))
        audit.write_json(root / "correction_ledger.json", self.ledger)
        audit.write_json(bundle / "manifest.json", {"attestation_status": "approved", "graded_records": 2115,
                        "incomplete_or_ungraded_records": 30, "correction_count": 6, "source_records": 2145})
        (bundle / "AUDITOR_ATTESTATION.md").write_text("SYNTHETIC_PRIVATE_ATTESTATION_SENTINEL")
        return root

    def test_full_export_regeneration_private_boundary_and_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = self.make_private_fixture(base)
            mapping = base / "private" / "mapping.json"
            release = base / "release"
            before = {str(p): audit.sha256(p) for p in root.rglob("*") if p.is_file()}
            audit.export_release(root, mapping, release)
            audit.verify_release(release)
            self.assertEqual(before, {str(p): audit.sha256(p) for p in root.rglob("*") if p.is_file()})
            for path in release.rglob("*"):
                if path.suffix in {".csv", ".json", ".md"}:
                    self.assertNotIn("SYNTHETIC_PRIVATE_", path.read_text())
            self.assertEqual(mapping.stat().st_mode & 0o777, 0o600)
            second = base / "second_release"
            audit.export_release(root, mapping, second)
            self.assertEqual((release / "census.csv").read_bytes(), (second / "census.csv").read_bytes())
            self.assertEqual((release / "corrections.csv").read_bytes(), (second / "corrections.csv").read_bytes())
            archive = base / "release.zip"
            audit.package_release(release, archive)
            with zipfile.ZipFile(archive) as handle:
                self.assertEqual(len(handle.namelist()), 10)
                self.assertTrue(all(item.date_time == (1980, 1, 1, 0, 0, 0) for item in handle.infolist()))
                self.assertTrue(all("mapping" not in name and "ATTESTATION" not in name for name in handle.namelist()))

    def test_reject_private_mapping_inside_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = self.make_private_fixture(base)
            with self.assertRaises(ValueError):
                audit.export_release(root, base / "release" / "mapping.json", base / "release")

    def test_reject_nonempty_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = self.make_private_fixture(base)
            output = base / "release"
            output.mkdir()
            (output / "unexpected.txt").write_text("not to overwrite")
            with self.assertRaises(ValueError):
                audit.export_release(root, base / "mapping.json", output)

    def test_reject_unapproved_attestation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = self.make_private_fixture(base)
            manifest_path = root / "full_bundle" / "manifest.json"
            metadata = json.loads(manifest_path.read_text())
            metadata["attestation_status"] = "pending"
            audit.write_json(manifest_path, metadata)
            with self.assertRaises(ValueError):
                audit.export_release(root, base / "mapping.json", base / "release")

    def test_reject_extra_release_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = self.make_private_fixture(base)
            release = base / "release"
            audit.export_release(root, base / "mapping.json", release)
            (release / "accidental-private-export.json").write_text("{}")
            with self.assertRaises(ValueError):
                audit.verify_release(release)


if __name__ == "__main__":
    unittest.main()
