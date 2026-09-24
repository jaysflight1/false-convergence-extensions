import unittest
import numpy as np
from src.iclr_cpu.lexical import reference_blind_text, choose
from src.iclr_cpu.splits import nested_splits


class LexicalTests(unittest.TestCase):
    def test_private_grade_fields_never_become_features(self):
        row={'audit_inputs':{'question':'Visible question','terminal_proposer_response':'Visible answer','hle_gold_answer':'NEVER_GOLD'},
             'human_audit':{'rationale':'NEVER_RATIONALE','final_outcome':'TC'},'automatic_grading':{'extracted_answer':'NEVER_EXTRACTED'},'run_id':'NEVER_ID'}
        result=reference_blind_text(row)
        self.assertEqual(result,{'question':'Visible question','answer':'Visible answer','combined':'Visible question\nVisible answer'})
        self.assertNotIn('NEVER',str(result))

    def test_outer_test_text_and_labels_cannot_select_hyperparameters(self):
        n=60;y=np.tile([0,1],30);groups=np.arange(n);split=nested_splits(y,groups)[0]
        text=['common text '+('green' if i%2 else 'blue') for i in range(n)]
        before=choose(text,y,split['inner_splits'])
        for i in split['test_idx']:text[i]='unseen heldout sentinel'
        altered=y.copy();altered[split['test_idx']]=1-altered[split['test_idx']]
        after=choose(text,altered,split['inner_splits'])
        self.assertEqual(before,after)
