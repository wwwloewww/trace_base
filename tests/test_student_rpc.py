import tempfile
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from trace_base.student_rpc import RemoteStudentActor, execute_request, make_request, serve_requests
from trace_base.student_mailbox import SignedStudentMailbox
from trace_base.providers import ProviderError
from trace_base.storage import Store
from trace_base.cli import load_config

class StudentRPCTests(unittest.TestCase):
    def test_truncation_diagnostics_reach_response_and_worker_report(self):
        error = ValueError('truncated student action')
        error.generation_diagnostics = {'generated_tokens': 40000, 'recent_unique_tokens': 1}
        self.student.complete.side_effect = error
        requests = [make_request('diag', 0, 'episode:user:0', self.identity, [], []),
                    make_request('diag', 1, 'stop', self.identity, [], [], operation='stop')]
        mailbox = SimpleNamespace(receive=lambda i,t: requests[i], publish=Mock())
        progress = []
        serve_requests(self.student, mailbox, run_id='diag', max_requests=1, progress=progress.append)
        response = mailbox.publish.call_args_list[0].args[1]['response']
        self.assertEqual(response['generation_diagnostics'], error.generation_diagnostics)
        self.assertEqual(progress[0]['generation_diagnostics'], error.generation_diagnostics)
        self.assertEqual(response['error_kind'], 'agent_error')

    def test_persistent_worker_serves_more_than_one_episode_budget(self):
        requests = [make_request('persistent', i, f'episode-{i//30}:turn-{i%30}',
                                  self.identity, [{'role':'user','content':str(i//30)}], [])
                    for i in range(60)]
        requests.append(make_request('persistent', 60, 'stop', self.identity, [], [], operation='stop'))
        mailbox = SimpleNamespace(receive=lambda i,t: requests[i], publish=Mock())
        result = serve_requests(self.student, mailbox, run_id='persistent', max_requests=9600, seconds=86400)
        self.assertEqual(result['generation_requests'], 60)
        self.assertEqual(self.student.complete.call_count, 60)
        self.assertEqual(self.student.complete.call_args_list[30].args[1], [{'role':'user','content':'1'}])

    def test_reusable_mailbox_ignores_old_sequence_not_future_sequence(self):
        root='https://trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com/visual-intelligence/example-namespace/trace-base/student-rpc/run/'
        caps={'request_get':[root+'request/current.json'], 'response_put':[root+'response/current.json']}
        opener=Mock(); response=Mock(); response.__enter__=Mock(return_value=response); response.__exit__=Mock(return_value=False)
        opener.open.return_value=response
        mailbox=SignedStudentMailbox('run',caps,worker=True,reusable=True,opener=opener)
        response.read.return_value=json.dumps({'sequence':9}).encode()
        self.assertIsNone(mailbox.receive(10,30))
        response.read.return_value=json.dumps({'sequence':10}).encode()
        self.assertEqual(mailbox.receive(10,30)['sequence'],10)
        response.read.return_value=json.dumps({'sequence':11}).encode()
        self.assertEqual(mailbox.receive(10,30)['sequence'],11)  # execute_request rejects it
        with self.assertRaises(ValueError):
            SignedStudentMailbox('run',caps,worker=True,reusable=False)

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.store=Store(Path(self.tmp.name)/'db',load_config('configs/pilot.toml'),True)
        self.addCleanup(self.store.db.close)
        self.identity={'model_id':'fixture','revision':'fixed','use_prompt':False}
        self.student=SimpleNamespace(model='fixture',identity=self.identity,complete=Mock(return_value={
            'model':'fixture','choices':[{'message':{'role':'assistant','content':'Hi'}}]}))

    def test_roundtrip_and_changed_identity_rejected_before_execution(self):
        replies={}
        def publish(i,r,timeout):replies[i]=execute_request(r,self.student,run_id='run',sequence=i)
        actor=RemoteStudentActor(run_id='run',identity=self.identity,store=self.store,
            publish=publish,receive=lambda i,t:replies.get(i))
        self.assertEqual(actor.complete('one',[{'role':'user','content':'Hi'}])['model'],'fixture')
        self.assertEqual(self.student.complete.call_count,1)
        request=make_request('run',1,'two',{'model_id':'other'},[],[])
        with self.assertRaises(ValueError):execute_request(request,self.student,run_id='run',sequence=1)
        self.assertEqual(self.student.complete.call_count,1)
        restarted=RemoteStudentActor(run_id='run',identity=self.identity,store=self.store,
            publish=Mock(),receive=Mock())
        with self.assertRaisesRegex(ProviderError,'reconciliation'):restarted.complete('one',[])
        restarted.publish.assert_not_called()

    def test_lost_response_times_out_and_stale_response_rejected(self):
        clock=[0.]
        actor=RemoteStudentActor(run_id='lost',identity=self.identity,store=self.store,
            publish=Mock(),receive=lambda i,t:None,timeout=2,clock=lambda:clock[0],
            sleep=lambda seconds:clock.__setitem__(0,clock[0]+seconds))
        with self.assertRaisesRegex(ProviderError,'timeout'):actor.complete('one',[])
        self.assertEqual(actor.publish.call_count,1)
        stale=RemoteStudentActor(run_id='stale',identity=self.identity,store=self.store,
            publish=Mock(),receive=lambda i,t:{'protocol':1,'run_id':'other'})
        with self.assertRaisesRegex(ProviderError,'identity'):stale.complete('one',[])

    def test_capabilities_are_exact_project_objects(self):
        root='https://trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com/visual-intelligence/example-namespace/trace-base/student-rpc/run/'
        caps={'request_put':[root+'request/000.json?signature=fixture'],
              'response_get':[root+'response/000.json?signature=fixture']}
        SignedStudentMailbox('run',caps)
        for bad in (root.replace('trace-base','other')+'request/000.json',root+'request/001.json'):
            with self.assertRaises(ValueError):SignedStudentMailbox('run',{**caps,'request_put':[bad]})

    def test_stop_ack_is_idempotent_and_does_not_generate(self):
        replies={}
        def publish(i,r,t):replies[i]=execute_request(r,self.student,run_id='stop',sequence=i)
        actor=RemoteStudentActor(run_id='stop',identity=self.identity,store=self.store,
            publish=publish,receive=lambda i,t:replies.get(i),max_requests=1)
        actor.complete('one',[])
        actor.close()
        actor.close()
        self.assertEqual(self.student.complete.call_count,1)
        self.assertEqual(len(replies),2)
        with self.assertRaises(ProviderError):actor.complete('after',[])

    def test_worker_loop_stops_and_idle_timeout_exits(self):
        requests=[make_request('worker',0,'one',self.identity,[],[]),
                  make_request('worker',1,'stop',self.identity,[],[],operation='stop')]
        mailbox=SimpleNamespace(receive=lambda i,t:requests[i],publish=Mock())
        result=serve_requests(self.student,mailbox,run_id='worker',max_requests=1)
        self.assertEqual(result,{'status':'stopped','generation_requests':1})
        self.assertEqual(mailbox.publish.call_count,2)
        self.assertEqual(self.student.complete.call_count,1)
        clock=[0.]
        mailbox.receive=lambda i,t:None
        with self.assertRaisesRegex(ProviderError,'timeout'):
            serve_requests(self.student,mailbox,run_id='worker',idle_seconds=2,
                clock=lambda:clock[0],sleep=lambda t:clock.__setitem__(0,clock[0]+t))
        self.assertEqual(clock[0],2)

    def test_worker_waits_for_slow_initial_user_simulation(self):
        clock = [0.]
        stop = make_request('worker', 0, 'stop', self.identity, [], [], operation='stop')
        mailbox = SimpleNamespace(
            receive=lambda i, t: stop if clock[0] >= 600 else None,
            publish=Mock())
        result = serve_requests(self.student, mailbox, run_id='worker',
            clock=lambda: clock[0], sleep=lambda t: clock.__setitem__(0, clock[0] + t))
        self.assertEqual(result['status'], 'stopped')
        self.assertEqual(clock[0], 600)

    def test_remote_errors_keep_agent_and_infrastructure_distinct(self):
        for index,error in enumerate((ValueError('secret detail'),ProviderError('secret detail'))):
            run='error'+str(index)
            self.student.complete.side_effect=error
            replies={}
            def publish(i,r,t):replies[i]=execute_request(r,self.student,run_id=run,sequence=i)
            actor=RemoteStudentActor(run_id=run,identity=self.identity,store=self.store,
                publish=publish,receive=lambda i,t:replies.get(i))
            with self.assertRaises(type(error)):actor.complete('one',[])
            self.assertNotIn('secret detail',str(replies))
