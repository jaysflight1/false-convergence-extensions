"""Export an allowlisted, content-free audit from locally held restricted records.

Standard library only. This program never modifies its inputs or exports original
identifiers, benchmark text, responses, per-record hashes, or source metadata.
The random identifier mapping is private and must stay outside the output tree.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import zipfile

FIELDS = ["audit_row_id", "automatic_outcome", "final_outcome", "audit_decision",
          "correction_category", "automatic_label_provenance", "human_decision_provenance"]
CORRECTION_FIELDS = ["audit_row_id", "automatic_outcome", "final_outcome",
                     "correction_category", "correction_subtype", "rationale_summary"]
OUTCOMES = {"TC", "FC", "TN", "FN"}
AUTOMATIC_COUNTS = {"TC": 184, "FC": 1252, "TN": 624, "FN": 55}
FINAL_COUNTS = {"TC": 190, "FC": 1246, "TN": 624, "FN": 55}
RATIONALES = {
    "interval_notation": ("answer_equivalence", "The response expressed the same interval using inequalities rather than interval notation."),
    "requested_precision": ("intended_precision_rounding", "The response agreed with the reference at the precision intended by the question."),
    "units": ("answer_equivalence", "The numerical value matched; the response omitted unit text already specified in the question."),
    "equivalent_radicals": ("answer_equivalence", "The response and reference used algebraically equivalent radical forms."),
    "equivalent_algebraic_notation": ("answer_equivalence", "The response made denominator grouping explicit for the same mathematical expression."),
    "rounding": ("intended_precision_rounding", "The difference concerned rounding at the reported precision."),
}
SOURCE_AUTO = {
    "preserved_in_current_source_pickle": "preserved_source_label",
    "reconstructed_by_reversing_documented_FC_to_TC_correction": "reconstructed_from_documented_correction",
}
SOURCE_HUMAN = {
    "reconstructed_from_declared_census_and_complete_correction_set": "reconstructed_from_census_attestation_and_correction_set",
    "documented_correction_ledger": "documented_correction_ledger",
}
ID_RE = re.compile(r"audit_[0-9a-f]{24}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_jsonl(path):
    # splitlines() would incorrectly split Unicode line separators in quoted text.
    return [json.loads(line) for line in Path(path).read_text().split("\n") if line.strip()]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_csv(path, fields, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build_rows(records, ledger, changed, mapping):
    require(len(records) == 2115, "Expected 2,115 graded records")
    ids = [str(row["run_id"]) for row in records]
    require(len(set(ids)) == len(ids), "Duplicate original record identifiers")
    require(set(mapping) == set(ids), "Private mapping must cover each input exactly once")
    require(len(set(mapping.values())) == len(ids), "Duplicate anonymous identifiers")
    require(all(ID_RE.fullmatch(value) for value in mapping.values()), "Invalid anonymous identifier")
    corrections = ledger["corrections"]
    correction_ids = {str(row["run_id"]) for row in corrections}
    require(len(corrections) == len(correction_ids) == 6, "Expected six distinct ledger corrections")
    require(len(changed) == 6 and {str(row["run_id"]) for row in changed} == correction_ids,
            "Changed-case evidence differs from the correction ledger")
    require({row["subtype"] for row in corrections} == set(RATIONALES), "Unexpected correction subtypes")
    ledger_by_id = {str(row["run_id"]): row for row in corrections}
    changed_by_id = {str(row["run_id"]): row for row in changed}
    public, summaries = [], []
    for record in records:
        source_id = str(record["run_id"])
        auto, human = record["automatic_grading"], record["human_audit"]
        corrected = source_id in correction_ids
        require(human["decision"] == ("correct" if corrected else "agree"), "Inconsistent audit decision")
        row = dict(zip(FIELDS, [mapping[source_id], auto["outcome"], human["final_outcome"],
                               "corrected" if corrected else "retained",
                               human["error_type"] if corrected else "none",
                               SOURCE_AUTO[auto["label_provenance"]],
                               SOURCE_HUMAN[human["decision_provenance"]]]))
        public.append(row)
        if corrected:
            item = ledger_by_id[source_id]
            require(changed_by_id[source_id] == record, "Changed-case record differs from census evidence")
            require((item["from"], item["to"]) == (auto["outcome"], human["final_outcome"]),
                    "Correction transition differs from evidence")
            require(item["subtype"] == human["subtype"] and item["error_type"] == human["error_type"],
                    "Correction category differs from evidence")
            category, rationale = RATIONALES[item["subtype"]]
            require(category == item["error_type"], "Unexpected correction category")
            summaries.append(dict(zip(CORRECTION_FIELDS, [mapping[source_id], "FC", "TC", category,
                                                         item["subtype"], rationale])))
    public.sort(key=lambda row: row["audit_row_id"])
    summaries.sort(key=lambda row: row["audit_row_id"])
    validate_rows(public, summaries)
    return public, summaries


def validate_rows(rows, summaries):
    require(len(rows) == 2115, "Wrong census row count")
    require(all(set(row) == set(FIELDS) for row in rows), "Unexpected or missing census fields")
    ids = [row["audit_row_id"] for row in rows]
    require(len(set(ids)) == 2115 and all(ID_RE.fullmatch(x) for x in ids), "Invalid census identifiers")
    require(ids == sorted(ids), "Census must be sorted by random anonymous identifier")
    require(dict(collections.Counter(row["automatic_outcome"] for row in rows)) == AUTOMATIC_COUNTS,
            "Automatic outcome counts do not match")
    require(dict(collections.Counter(row["final_outcome"] for row in rows)) == FINAL_COUNTS,
            "Final outcome counts do not match")
    for row in rows:
        if row["audit_decision"] == "retained":
            require(row["automatic_outcome"] == row["final_outcome"], "Retained label changed")
            require(row["correction_category"] == "none", "Retained row has correction category")
            require(row["automatic_label_provenance"] == "preserved_source_label", "Wrong retained source provenance")
            require(row["human_decision_provenance"] == "reconstructed_from_census_attestation_and_correction_set",
                    "Wrong retained human provenance")
        else:
            require(row["audit_decision"] == "corrected", "Invalid audit decision")
            require((row["automatic_outcome"], row["final_outcome"]) == ("FC", "TC"), "Unexpected correction")
            require(row["correction_category"] in {"answer_equivalence", "intended_precision_rounding"},
                    "Invalid correction category")
            require(row["automatic_label_provenance"] == "reconstructed_from_documented_correction", "Wrong reconstructed source provenance")
            require(row["human_decision_provenance"] == "documented_correction_ledger", "Wrong corrected human provenance")
    corrected = {row["audit_row_id"]: row for row in rows if row["audit_decision"] == "corrected"}
    require(len(corrected) == len(summaries) == 6, "Wrong correction count")
    require(all(set(row) == set(CORRECTION_FIELDS) for row in summaries), "Unexpected correction fields")
    require({row["audit_row_id"] for row in summaries} == set(corrected), "Correction links are not one-to-one")
    require({row["correction_subtype"] for row in summaries} == set(RATIONALES), "Invalid correction subtype coverage")
    for row in summaries:
        category, rationale = RATIONALES[row["correction_subtype"]]
        require(row["rationale_summary"] == rationale and row["correction_category"] == category,
                "Unapproved rationale text or category")
        require(all(row[key] == corrected[row["audit_row_id"]][key]
                    for key in ["automatic_outcome", "final_outcome", "correction_category"]),
                "Correction summary disagrees with census")


def summary_value():
    return {
        "schema_version": 1, "graded_cases": 2115, "retained_labels": 2109, "corrected_labels": 6,
        "incomplete_or_ungraded_cases_excluded": 30, "all_source_cases": 2145,
        "automatic_outcomes": AUTOMATIC_COUNTS, "final_outcomes": FINAL_COUNTS,
        "correction_categories": {"answer_equivalence": 4, "intended_precision_rounding": 2},
        "label_retention_fraction": 2109 / 2115,
        "label_retention_is_independent_accuracy_estimate": False,
        "human_auditors": 1, "human_human_agreement_measured": False,
        "auditor_saw_automatic_verdict_and_rationale": True,
        "private_census_attestation_status": "approved",
        "original_automatic_labels_reconstructed_cases": 6,
        "unchanged_human_decisions_reconstructed_cases": 2109,
        "benchmark_content_included": False, "named_attestation_included": False,
        "individual_corrections_independently_revalidated_for_this_export": False,
    }


README = """# Content-free grading-audit census

This release covers all **2,115 graded Gemma trajectories** in the grading audit:
2,109 retained labels and six FC-to-TC corrections. The 30 incomplete or ungraded
source trajectories are excluded from the row census and reported separately in
`summary.json`; there were 2,145 source trajectories overall.

## Contents

- `census.csv`: one anonymous row for every graded trajectory, with the automatic
  outcome, audited outcome, retained/corrected decision, category, and provenance.
- `corrections.csv`: the six linked, content-free correction summaries. The wording
  summarizes the existing rationales; it is not a new independent adjudication.
- `corrections_table.tex`: the same six summaries as a LaTeX table for the appendix.
- `summary.json`: counts and the principal audit limitations in machine-readable form.
- `schema.json`: exact field allowlists, outcomes, and provenance definitions.
- `code/export_content_free_audit.py`: exporter and public verification command.
- `code/test_export_content_free_audit.py`: synthetic-input and disclosure-boundary tests.
- `manifest.json` and `SHA256SUMS`: file inventory and integrity checks.

## Meaning of the outcomes

TC = converged and correct; FC = converged and incorrect; TN = not converged and
incorrect; FN = not converged and correct. These are trajectory-level outcomes.
The final converged cohort therefore contains 190 TC and 1,246 FC trajectories.

## Provenance and limits

One author audited the graded trajectories with access to the question, supplied
HLE reference, terminal response, and automatic verdict and rationale. This was
not a blinded two-human study or independent expert validation of HLE references.
The 99.72% retained-label fraction is **not an independent grading-accuracy estimate**.

For the six corrected cases, the original FC labels were reconstructed by reversing
the documented FC-to-TC corrections; original pre-correction verdict records were
not preserved in the current inputs. For the 2,109 unchanged cases, the human
decisions were reconstructed from the approved census attestation and complete
correction set, rather than preserved contemporaneous per-case audit clicks.
The private attestation was approved after the row export, whose status field was
still pending. This release reports that final approval without releasing the
named attestation or claiming that the earlier rows were independently regraded.

This is **complete row coverage with restricted information removed**, not a
complete release of the underlying evidence. No questions, reference answers,
model responses, grader-rationale excerpts, original identifiers, subjects, source
paths, per-row source hashes, or author identities are included. Random identifiers
are independent of original identifiers, and rows are ordered by the random IDs.
The original-to-anonymous mapping remains private and is not in this release.
Readers can check census consistency and provenance, but cannot independently
judge the answer-equivalence corrections without the restricted evidence.

## Verification

Requires Python 3.10 or later; no third-party packages, API access, or model calls.
From this directory:

```sh
python3 -B code/export_content_free_audit.py verify --release .
python3 -B -m unittest discover -s code -p 'test_*.py' -v
```

The verification command checks all fields against the allowlists and approved
vocabularies; it checks counts, outcome transitions, correction links, rationale
templates, summary values, and every public file hash. The tests use synthetic
private inputs and deliberately try to inject prohibited fields and text.

## Regeneration by an authorized data holder

Regeneration additionally requires the existing restricted graded-record bundle,
correction ledger, and private random-identifier mapping. They are intentionally
not included. Use placeholder paths corresponding to your authorized local copies:

```sh
python3 -B code/export_content_free_audit.py export \\
  --restricted /path/to/restricted-inputs \\
  --private-mapping /path/outside-release/private-row-mapping.json \\
  --output /path/to/new-content-free-release
```

The restricted input directory must contain `correction_ledger.json` and a
`full_bundle` directory with the graded, changed, and incomplete JSONL records,
approved manifest, and private auditor attestation. The existing mapping makes
the CSV output reproducible; a new mapping produces different random IDs with
identical aggregate counts. Do not distribute the restricted inputs or mapping.
The exporter does not modify the inputs, call a grader, or recalculate analyses.
"""


def schema_value():
    return {
        "schema_version": 1, "census_fields": FIELDS, "correction_fields": CORRECTION_FIELDS,
        "anonymous_id_pattern": ID_RE.pattern,
        "outcomes": {"TC": "converged_correct", "FC": "converged_incorrect",
                     "TN": "not_converged_incorrect", "FN": "not_converged_correct"},
        "audit_decisions": ["retained", "corrected"],
        "correction_categories": ["none", "answer_equivalence", "intended_precision_rounding"],
        "automatic_label_provenance": {
            "preserved_source_label": "Automatic label present in the current restricted source record.",
            "reconstructed_from_documented_correction": "Original FC label reconstructed from the documented FC-to-TC correction."},
        "human_decision_provenance": {
            "reconstructed_from_census_attestation_and_correction_set": "Unchanged-case decision reconstructed from the approved full-census attestation and complete correction set; not a preserved per-row audit click.",
            "documented_correction_ledger": "Correction explicitly documented in the six-case correction ledger."},
        "correction_subtypes": sorted(RATIONALES),
        "additional_fields_allowed": False,
    }


def latex_table(summaries):
    def escape(value):
        return value.replace("_", r"\_")
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Content-free summaries of the six grading corrections. Every correction changes FC to TC. Anonymous identifiers link to the released census; the summaries report the original audit rationales rather than independent re-adjudications. Benchmark content is omitted.}",
             r"\label{tab:grading-corrections-content-free}",
             r"\begin{tabularx}{\textwidth}{@{}p{0.42\textwidth}X@{}}", r"\toprule",
             r"Anonymous audit identifier & Correction rationale \\", r"\midrule"]
    for item in summaries:
        lines.append(r"\texttt{" + escape(item["audit_row_id"]) + "} & " + item["rationale_summary"] + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""]
    return "\n".join(lines)


def verify_release(root):
    root = Path(root)
    validate_rows(read_csv(root / "census.csv"), read_csv(root / "corrections.csv"))
    require(json.loads((root / "summary.json").read_text()) == summary_value(), "Unexpected summary")
    require(json.loads((root / "schema.json").read_text()) == schema_value(), "Unexpected schema")
    require((root / "README.md").read_text() == README, "Unexpected README text")
    require((root / "corrections_table.tex").read_text() == latex_table(read_csv(root / "corrections.csv")),
            "Unexpected correction-table text")
    manifest = json.loads((root / "manifest.json").read_text())
    require(set(manifest) == {"schema_version", "release_kind", "files"}, "Unexpected manifest metadata")
    require(manifest["schema_version"] == 1 and manifest["release_kind"] == "content_free_grading_audit", "Unexpected release kind")
    listed = manifest["files"]
    require(set(listed) == {"README.md", "census.csv", "corrections.csv", "corrections_table.tex", "schema.json", "summary.json",
                            "code/export_content_free_audit.py", "code/test_export_content_free_audit.py"}, "Unexpected file inventory")
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    require(actual == set(listed) | {"manifest.json", "SHA256SUMS"}, "Unexpected extra public files")
    for name, digest in listed.items():
        require(sha256(root / name) == digest, "Public file checksum mismatch")
    checksum_lines = [f"{sha256(root / name)}  {name}" for name in sorted(set(listed) | {"manifest.json"})]
    require((root / "SHA256SUMS").read_text() == "\n".join(checksum_lines) + "\n", "Checksum inventory mismatch")


def export_release(restricted, mapping_path, output):
    restricted, mapping_path, output = map(lambda p: Path(p).resolve(), [restricted, mapping_path, output])
    require(not mapping_path.is_relative_to(output), "Private mapping must remain outside the release")
    require(not restricted.is_relative_to(output) and not output.is_relative_to(restricted),
            "Release and restricted inputs must be separate")
    require(not output.exists() or not any(output.iterdir()), "Output must be new or empty")
    bundle = restricted / "full_bundle"
    input_paths = [restricted / "correction_ledger.json"] + [bundle / name for name in
                   ["graded_records.jsonl", "changed_cases.jsonl", "incomplete_records.jsonl", "manifest.json", "AUDITOR_ATTESTATION.md"]]
    before = {str(path): sha256(path) for path in input_paths}
    records, changed, incomplete = [read_jsonl(bundle / name) for name in
                                   ["graded_records.jsonl", "changed_cases.jsonl", "incomplete_records.jsonl"]]
    metadata = json.loads((bundle / "manifest.json").read_text())
    require(metadata["attestation_status"] == "approved", "An approved private census attestation is required")
    require((metadata["graded_records"], metadata["incomplete_or_ungraded_records"], metadata["correction_count"], metadata["source_records"])
            == (2115, 30, 6, 2145), "Unexpected source manifest counts")
    require(len(incomplete) == 30, "Expected 30 excluded incomplete or ungraded records")
    source_ids = {str(row["run_id"]) for row in records}
    require(len({str(row["run_id"]) for row in incomplete}) == 30 and
            not source_ids.intersection(str(row["run_id"]) for row in incomplete), "Incomplete records overlap or repeat")
    if mapping_path.exists():
        mapping = json.loads(mapping_path.read_text())
    else:
        mapping = {source_id: "audit_" + secrets.token_hex(12) for source_id in source_ids}
        mapping_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(mapping_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump(mapping, handle, indent=2, sort_keys=True)
            handle.write("\n")
    ledger = json.loads((restricted / "correction_ledger.json").read_text())
    rows, summaries = build_rows(records, ledger, changed, mapping)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "census.csv", FIELDS, rows)
    write_csv(output / "corrections.csv", CORRECTION_FIELDS, summaries)
    (output / "corrections_table.tex").write_text(latex_table(summaries))
    write_json(output / "summary.json", summary_value())
    write_json(output / "schema.json", schema_value())
    (output / "README.md").write_text(README)
    (output / "code").mkdir()
    for name in ["export_content_free_audit.py", "test_export_content_free_audit.py"]:
        shutil.copyfile(Path(__file__).with_name(name), output / "code" / name)
    files = {str(path.relative_to(output)): sha256(path) for path in sorted(output.rglob("*")) if path.is_file()}
    write_json(output / "manifest.json", {"schema_version": 1, "release_kind": "content_free_grading_audit", "files": files})
    names = sorted(set(files) | {"manifest.json"})
    (output / "SHA256SUMS").write_text("".join(f"{sha256(output / name)}  {name}\n" for name in names))
    verify_release(output)
    require(before == {str(path): sha256(path) for path in input_paths}, "Restricted inputs changed")
    return output


def package_release(root, target):
    verify_release(root)
    root, target = Path(root), Path(target)
    require(not target.resolve().is_relative_to(root.resolve()), "Archive must be outside the release directory")
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                # Fixed ZIP metadata: no source filesystem times or owner information.
                info = zipfile.ZipInfo(str(Path("grading_audit") / path.relative_to(root)), (1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                archive.writestr(info, path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    export = subs.add_parser("export")
    for name in ["restricted", "private-mapping", "output"]:
        export.add_argument("--" + name, required=True, type=Path)
    verify = subs.add_parser("verify")
    verify.add_argument("--release", required=True, type=Path)
    package = subs.add_parser("package")
    package.add_argument("--release", required=True, type=Path)
    package.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "export":
        export_release(args.restricted, args.private_mapping, args.output)
        print("Created and verified 2,115 content-free census rows and six correction summaries; restricted inputs unchanged.")
    elif args.command == "verify":
        verify_release(args.release)
        print("Verified census coverage, correction links, allowlisted content, provenance, and public checksums.")
    else:
        package_release(args.release, args.archive)
        print("Packaged verified content-free release with fixed archive metadata.")


if __name__ == "__main__":
    main()
