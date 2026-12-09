import unittest
from dormant_kv.benchmark_playbook import privileged_difference,whole_rule_playbook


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
