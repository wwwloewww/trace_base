import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock

from trace_base.call_limits import CallLimits
from trace_base.local_user import LocalUser, RoleSeparatedActor
from trace_base.student_actor import StudentActor


class LocalUserTests(unittest.TestCase):
    def test_thinking_setting_is_exclusive_to_simulator_requests(self):
        student = Mock(model='fixed', identity={'enable_thinking': False})
        user = Mock(enable_thinking=True, max_new_tokens=2048)
        actor = RoleSeparatedActor(student, user)
        actor.complete('ep:user:0', [{'role':'system','content':'private'}])
        actor.complete('ep:agent:0', [{'role':'system','content':'public'}], [])
        self.assertEqual(user.complete.call_count, 1)
        self.assertEqual(student.complete.call_count, 1)
        self.assertFalse(actor.identity['enable_thinking'])
        self.assertTrue(actor.identity['local_user_decoding']['enable_thinking'])
        self.assertNotIn('private', str(student.complete.call_args))

    def test_shared_weights_do_not_share_role_history_or_attempt_counts(self):
        actor = StudentActor(SimpleNamespace(), SimpleNamespace(chat_template='fixed'),
            model_id='Qwen/Qwen3-8B', revision='fixed', weight_manifest_hash='fixed',
            use_prompt=False, mock=False)
        user = LocalUser(actor)
        limits = CallLimits(40, 80, 1200)
        private = [{'role':'system', 'content':'PRIVATE_USER_SCENARIO'},
                   {'role':'user', 'content':'Hi! How can I help you today?'}]
        public = [{'role':'system', 'content':'AGENT_POLICY'},
                  {'role':'user', 'content':'I need a return.'}]
        with patch('trace_base.student_actor.student_turn', return_value={
                'message':{'role':'assistant','content':'I need a return.'}, 'generation':{}}) as turn:
            limits.bind(user, 'user').complete('ep:user:0', private)
            limits.bind(actor, 'agent').complete('ep:agent:0', public, [])
        self.assertEqual(limits.attempts, {'agent':1, 'user':1})
        self.assertEqual(turn.call_args_list[0].args[2], private)
        self.assertEqual(turn.call_args_list[1].args[2], public)
        self.assertNotIn('PRIVATE_USER_SCENARIO', str(turn.call_args_list[1]))
        self.assertEqual(user.identity['student_identity'], actor.identity)

    def test_prompt_conditioned_actor_and_wrong_role_are_rejected(self):
        with self.assertRaises(ValueError):
            LocalUser(SimpleNamespace(identity={'use_prompt':True}))
        actor = SimpleNamespace(identity={'use_prompt':False}, model='fixed')
        user = LocalUser(actor)
        with self.assertRaises(ValueError):
            user.complete('ep:agent:0', [])
        with self.assertRaises(ValueError):
            user.complete('ep:user:0', [], [{'type':'function'}])
