import copy
import json
import unittest
from trace_base.behavior_judge import PROMPT, validate_spec, validated_checks, result_key, evaluate

class BehaviorJudgeTests(unittest.TestCase):
    def test_format_repair_is_bounded_and_valid_cache_is_reused(self):
        spec = self.spec
        episode = dict(self.episode, split='train_demo')
        class Store:
            def __init__(inner):
                inner.data = {'spec': spec, 'episode:e:result': episode}
            def stage(inner, name): return inner.data.get(name)
            def stage_order(inner, name): return 0 if name == 'spec' else 1
            def save_stage(inner, name, value, predecessor=None): inner.data[name] = value
        class Provider:
            model, mock = 'judge', False
            def __init__(inner, valid): inner.calls, inner.valid = [], valid
            def complete(inner, key, messages, **kwargs):
                inner.calls.append((key, kwargs))
                content = json.dumps(self.verdict) if inner.valid and len(inner.calls) == 4 else '{}'
                return {'choices': [{'message': {'content': content}}]}
        store, provider = Store(), Provider(True)
        cfg = {'api': {'judge': 'judge'}}
        evaluate(provider, store, 'spec', 'e', cfg, repair_invalid=True)
        self.assertEqual(len(provider.calls), 4)
        self.assertEqual(provider.calls[-1][1]['response_format'], {'type': 'json_object'})
        evaluate(provider, store, 'spec', 'e', cfg, repair_invalid=True)
        self.assertEqual(len(provider.calls), 4)
        invalid = Provider(False)
        with self.assertRaises(ValueError):
            evaluate(invalid, Store(), 'spec', 'e', cfg, repair_invalid=True)
        self.assertEqual(len(invalid.calls), 6)

    def setUp(self):
        self.spec = {'checks': {'confirm': [{'kind':'transcript_criterion',
            'applicability':'mutation requested','requirement':'confirm before executing'}]},
            'evaluator': {'kind':'transcript_llm_v1','model':'judge','prompt':PROMPT,
                          'temperature':0.0,'max_tokens':4096}}
        self.episode = {'messages':[{'role':'user','content':'cancel'},
            {'role':'assistant','content':'Please confirm'}]}
        self.verdict = {'checks':[{'name':'confirm','verdict':'PASS','rationale':'observed',
                                  'evidence_message_indices':[1]}]}

    def test_evidence_and_exact_criteria_are_required(self):
        validate_spec(self.spec, {'api':{'judge':'judge'}})
        self.assertTrue(validated_checks(self.spec,self.episode,self.verdict)['confirm'][0]['passed'])
        mixed=copy.deepcopy(self.verdict);mixed['checks'][0]['evidence_message_indices']=[0,1]
        self.assertTrue(validated_checks(self.spec,self.episode,mixed)['confirm'][0]['passed'])
        for indices in ([],[0],[2],[1,1]):
            bad=copy.deepcopy(self.verdict);bad['checks'][0]['evidence_message_indices']=indices
            with self.assertRaises(ValueError): validated_checks(self.spec,self.episode,bad)
        bad=copy.deepcopy(self.verdict);bad['checks'][0]['name']='different'
        with self.assertRaises(ValueError): validated_checks(self.spec,self.episode,bad)

    def test_training_screening_requires_provenance_and_complete_verdicts(self):
        spec = copy.deepcopy(self.spec)
        spec['training_screening_checks'] = {'grounding': copy.deepcopy(spec['checks']['confirm'])}
        with self.assertRaisesRegex(ValueError, 'provenance'):
            validate_spec(spec)
        for split in ('train_diagnose', 'validation'):
            spec['training_screening_source'] = {'split': split}
            validate_spec(spec)
        spec['training_screening_source'] = {'split': 'test'}
        with self.assertRaisesRegex(ValueError, 'provenance'):
            validate_spec(spec)
        spec['training_screening_source'] = {'split': 'validation'}
        with self.assertRaisesRegex(ValueError, 'exactly'):
            validated_checks(spec, self.episode, self.verdict)
        verdict = copy.deepcopy(self.verdict)
        verdict['checks'].append({**verdict['checks'][0], 'name': 'grounding', 'verdict': 'FAIL'})
        self.assertFalse(validated_checks(spec, self.episode, verdict)['grounding'][0]['passed'])
        spec['training_screening_checks']['confirm'] = spec['checks']['confirm']
        with self.assertRaisesRegex(ValueError, 'replace'):
            validate_spec(spec)

    def test_fail_and_na_are_distinct_and_identity_binds_transcript(self):
        for verdict,passed,applicable in [('FAIL',False,True),('NA',True,False)]:
            row=copy.deepcopy(self.verdict);row['checks'][0]['verdict']=verdict
            check=validated_checks(self.spec,self.episode,row)['confirm'][0]
            self.assertEqual((check['passed'],check['applicable']),(passed,applicable))
        changed=copy.deepcopy(self.episode);changed['messages'][1]['content']='Done'
        self.assertNotEqual(result_key(self.spec,self.episode),result_key(self.spec,changed))
        changed=copy.deepcopy(self.spec);changed['evaluator']['prompt']='changed'
        with self.assertRaises(ValueError): validate_spec(changed)

    def test_reasoning_rescore_has_distinct_identity_and_rejects_wrong_provider(self):
        original = dict(self.spec, capability_id='cap')
        rescored = {**original, 'criteria_source_stage': 'original',
                    'evaluator': {**original['evaluator'], 'model': 'qwen4-max',
                                  'enable_thinking': True, 'reasoning_effort': 'xhigh'}}
        episode = dict(self.episode, split='train_demo')
        self.assertNotEqual(result_key(original, episode), result_key(rescored, episode))
        validate_spec(rescored, {'api': {'judge': 'judge'}})
        class Store:
            def stage(inner, name):
                return {'original': original, 'new': rescored, 'episode:e:result': episode}.get(name)
            def stage_order(inner, name): return 0 if name == 'original' else 1
        class Provider:
            model, mock, enable_thinking, reasoning_effort = 'qwen4-max', False, False, None
        with self.assertRaisesRegex(ValueError, 'reasoning differs'):
            evaluate(Provider(), Store(), 'new', 'e', {'api': {'judge': 'judge'}})

    def test_rescoring_preserves_original_criteria_source(self):
        from trace_base.behavior_judge import criteria_source
        original = dict(self.spec, capability_id='cap')
        class Store:
            def stage(inner, key): return original if key == 'old' else None
        revised = {**original, 'criteria_source_stage': 'old'}
        self.assertEqual(criteria_source(Store(), 'new', revised), 'old')
        changed = copy.deepcopy(revised)
        changed['checks']['confirm'][0]['requirement'] = 'different rule'
        with self.assertRaisesRegex(ValueError, 'preserve original'):
            criteria_source(Store(), 'new', changed)
