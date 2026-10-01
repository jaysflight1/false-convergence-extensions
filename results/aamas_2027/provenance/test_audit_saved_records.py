import json
import tempfile
import unittest
from pathlib import Path
from audit_saved_records import answer_lines, describe, jsonl, rewrite_summary, sha, style_microedit, transition_summary


class AuditTests(unittest.TestCase):
    def test_transitions_and_missing_are_separate(self):
        rows=[{'baseline_correct':a,'correct':b} for a,b in [(True,True),(True,False),(False,True),(False,True),(False,False),(None,True),(False,None),(None,None)]]
        r=transition_summary(rows)
        self.assertEqual(r['paired_grades'],5)
        self.assertEqual(r['transition_counts']['incorrect_to_correct'],2)
        self.assertEqual(r['missing_grade_counts'],{'both':1,'initial_only':1,'terminal_only':1})
        self.assertAlmostEqual(r['accuracy_difference'],.2)
        self.assertEqual(r['mcnemar_two_sided_exact_p'],1.)

    def test_mcnemar_exact_tail(self):
        r=transition_summary([{'baseline_correct':False,'correct':True} for _ in range(5)])
        self.assertEqual(r['mcnemar_two_sided_exact_p'],.0625)

    def test_microedit_branches_and_answer_preservation(self):
        for original in ['**Reasoning:** x\nANSWER: A','Reasoning: x\nANSWER: B','Answer: C\n','Answer: D']:
            edited=style_microedit(original)
            self.assertNotEqual(original,edited)
            self.assertEqual(answer_lines(original),answer_lines(edited))
            self.assertLessEqual(abs(len(edited)-len(original)),4)

    def test_unicode_line_separator_in_json_is_not_record_boundary(self):
        with tempfile.TemporaryDirectory() as p:
            path=Path(p)/'test.jsonl'
            path.write_text(json.dumps({'text':'a\u2028b'},ensure_ascii=False)+'\n')
            self.assertEqual(jsonl(path),[{'text':'a\u2028b'}])

    def test_duplicates_conflicts_and_missing_runtime(self):
        old='Reasoning: x\nANSWER: A';new=style_microedit(old)
        src={'run_id':'synthetic','original_proposer_input':old}
        man={'run_id':'synthetic','condition':'style_only','counterfactual_proposer_input':new,
             'original_proposer_input_sha256':sha(old),'counterfactual_proposer_input_sha256':sha(new)}
        runtime={'source_run_id':'synthetic','condition':'style_only','counterfactual_proposer_input':new}
        results=[{'source_run_id':'synthetic','condition':'style_only'}]
        out=rewrite_summary([src],[man],[runtime,runtime],results)
        self.assertEqual(out['runtime_input_coverage']['duplicate_rows'],1)
        self.assertEqual(out['runtime_input_coverage']['exact_manifest_matches'],1)
        conflict=dict(runtime,counterfactual_proposer_input='different')
        out=rewrite_summary([src],[man],[runtime,conflict],results)
        self.assertEqual(out['runtime_input_coverage']['conflicting_condition_keys'],1)
        out=rewrite_summary([src],[man],[],results)
        self.assertEqual(out['runtime_input_coverage']['unique_condition_keys'],0)
        with self.assertRaises(AssertionError):rewrite_summary([src],[man,man],[],results)
        self.assertNotIn('synthetic',json.dumps(out))
        self.assertNotIn('Reasoning: x',json.dumps(out))

    def test_quantiles_interpolate(self):
        self.assertEqual(describe([0,10])['p05'],.5)
        self.assertEqual(describe([])['median'],None)

if __name__=='__main__':unittest.main()
