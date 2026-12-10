import unittest
from dormant_kv.benchmark_playbook import privileged_difference,whole_rule_playbook
from dormant_kv.benchmark_playbook import PLAYBOOK_BUDGET_EXCEPTION,validate_playbook_exception


class TrainOnlyPlaybookTests(unittest.TestCase):
    def test_only_the_added_privilege_is_extracted(self):
        beginning='private normal task context\n'
        ending='<|im_start|>assistant\n'
        student=beginning+ending
        teacher=beginning+'<|im_start|>user\nCorrect this decision using tool evidence.<|im_end|>\n'+ending
        value=privileged_difference(student,teacher)
        self.assertIn('Correct this decision',value)
        self.assertNotIn('private normal task context',value)
        with self.assertRaises(ValueError):privileged_difference(student,student)

    def test_whole_rules_are_budgeted_without_regeneration_or_padding(self):
        class Tokenizer:
            def encode(self,text,**kwargs):return text.split()
        rules='\n'.join(f'{i}. '+('evidence '*39)+'.' for i in range(1,19))
        value,count,tokens=whole_rule_playbook(rules,Tokenizer())
        self.assertTrue(10<=count<=15);self.assertTrue(400<=tokens<=600)
        self.assertEqual(len(value.strip().splitlines()),count)
        self.assertTrue(value.rstrip().endswith('.'))
        with self.assertRaises(ValueError):whole_rule_playbook('1. Short rule.',Tokenizer())

    def test_exact_approved_cache_can_keep_twelve_rules_at_354_tokens(self):
        class Tokenizer:
            def encode(self,text,**kwargs):return list(range(354 if len(text.strip().splitlines())==12 else 300))
        text='\n'.join(f'{i}. Complete rule.' for i in range(1,13))
        e=PLAYBOOK_BUDGET_EXCEPTION
        bindings={'source_cache_sha256':e['source_cache_sha256'],'pool_sha256':e['source_pool_manifest_sha256'],
            'base_sha256':e['base_selection_sha256'],'split_sha256':e['split_sha256']}
        with self.assertRaises(ValueError):whole_rule_playbook(text,Tokenizer())
        value,count,tokens=whole_rule_playbook(text,Tokenizer(),budget_exception=e,**bindings)
        self.assertEqual((count,tokens),(12,354));self.assertEqual(value.strip(),text)
        for key in bindings:
            bad={**bindings,key:'0'*64}
            with self.assertRaises(PermissionError):whole_rule_playbook(text,Tokenizer(),budget_exception=e,**bad)
        with self.assertRaises(PermissionError):whole_rule_playbook('1. Partial.',Tokenizer(),budget_exception=e,**bindings)
