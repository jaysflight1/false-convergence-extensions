import json
from pathlib import Path
import tempfile
import unittest

from src.iclr_reasoning_analysis import evaluation as ev
from src.iclr_reasoning_analysis import verify


class CompletionAmendmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'resume_v2.py'
        self.source.write_text('# synthetic source only\n')
        self.parent = {'protocol_sha256': 'protocol', 'prompt_sha256': 'prompt', 'source_sha256': 'source'}
        self.parent_hash = ev.base.json_hash(self.parent)
        (self.root / 'identity.json').write_text(json.dumps({'identity': self.parent, 'identity_sha256': self.parent_hash}))
        self.amendment = {'additional_max_output_tokens': 32768, 'research_cases_complete_at_amendment': 890,
                          'scientific_analysis_protocol_changed': False, 'completion_attempts_per_case': 3,
                          'total_usage_cap_usd': 95, 'parent_identity_sha256': self.parent_hash,
                          'original_protocol_sha256': 'protocol', 'original_prompt_sha256': 'prompt',
                          'original_collector_source_sha256': 'source'}
        self.public = self.root / 'amendment.json'
        self.public.write_text(json.dumps(self.amendment))
        self.wrapper_identity = {'amendment_sha256': ev.base.file_hash(self.public),
                                 'source_sha256': ev.base.file_hash(self.source),
                                 'parent_identity_sha256': self.parent_hash,
                                 'parent_identity_file_sha256': ev.base.file_hash(self.root / 'identity.json')}
        receipt = {'identity': self.wrapper_identity, 'identity_sha256': ev.base.json_hash(self.wrapper_identity)}
        (self.root / 'completion_amendment_identity.json').write_text(json.dumps(receipt))
        self.manifest = {'completion_amendment': {
            **{k: self.wrapper_identity[k] for k in ('amendment_sha256', 'source_sha256', 'parent_identity_sha256')},
            'identity_sha256': receipt['identity_sha256'],
            'identity_file_sha256': ev.base.file_hash(self.root / 'completion_amendment_identity.json'),
            'additional_max_output_tokens': 32768, 'research_cases_complete_at_amendment': 890,
            'scientific_analysis_protocol_changed': False, 'amended_case_count': 1,
            'preserved_pre_amendment_items': 892, 'pre_amendment_item_hashes_preserved': True}}

    def check(self):
        return ev.validate_completion_amendment(self.root, self.manifest, self.parent, self.public, self.source)

    def test_bound_technical_amendment_is_valid(self):
        self.assertEqual(self.check()['additional_max_output_tokens'], 32768)

    def test_independent_receipt_verification_matches(self):
        verify.verify_completion_amendment(self.root, self.manifest, self.parent,
                                           self.check(), self.public, self.source)

    def test_independent_receipt_verification_rejects_changed_binding(self):
        binding = self.check()
        binding['amended_case_count'] = 2
        with self.assertRaises(ValueError):
            verify.verify_completion_amendment(self.root, self.manifest, self.parent,
                                               binding, self.public, self.source)

    def test_undisclosed_amendment_fails(self):
        self.manifest = {}
        with self.assertRaises(ValueError):
            self.check()

    def test_changed_resume_source_fails(self):
        self.source.write_text('# changed\n')
        with self.assertRaises(ValueError):
            self.check()

    def test_changed_public_amendment_fails(self):
        self.public.write_text(self.public.read_text() + '\n')
        with self.assertRaises(ValueError):
            self.check()

    def test_scientific_protocol_change_rejected(self):
        self.manifest['completion_amendment']['scientific_analysis_protocol_changed'] = True
        with self.assertRaises(ValueError):
            self.check()

    def test_unpreserved_original_outputs_rejected(self):
        self.manifest['completion_amendment']['pre_amendment_item_hashes_preserved'] = False
        with self.assertRaises(ValueError):
            self.check()

    def test_invalid_final_amended_count_rejected(self):
        for invalid in (0, True, 547):
            self.manifest['completion_amendment']['amended_case_count'] = invalid
            with self.subTest(count=invalid), self.assertRaises(ValueError):
                self.check()


if __name__ == '__main__':
    unittest.main()
