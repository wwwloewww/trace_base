"""Concurrent coordinators must never overwrite the fifth GPU's mailbox."""
import json,sys,tempfile,threading,time,unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import cross_model_control as control

class DispatchTests(unittest.TestCase):
    def test_verified_completion_admits_next_job_without_waiting_for_idle_heartbeat(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);file=folder/'plan.json';entries=[(file,{'slot':1,'id':'finished-job'})]
            state={'stage':'running','command_id':'finished-job','time':100}
            self.assertFalse(control.slot_ready(1,state,entries,now=101))
            receipt=folder/'retrieval.json';receipt.write_text('{}')
            self.assertFalse(control.slot_ready(1,state,entries,now=101))
            receipt.write_text('{"full_oss_readback_verified": true}')
            self.assertTrue(control.slot_ready(1,state,entries,now=101))
            self.assertFalse(control.slot_ready(1,state,entries,now=221))
            self.assertFalse(control.slot_ready(1,{**state,'command_id':'unknown-job'},entries,now=101))
            self.assertFalse(control.slot_ready(1,{**state,'stage':'result_upload_failed'},entries,now=101))
            pending=folder/'pending'/'plan.json';pending.parent.mkdir()
            self.assertFalse(control.slot_ready(1,state,entries+[(pending,{'slot':1,'id':'pending-job'})],now=101))

    def test_two_coordinators_only_admit_one_pending_command_per_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);barrier=threading.Barrier(2)
            def create(slot,identity,*unused,**kwargs):
                time.sleep(.02);folder=root/'jobs'/f'slot{slot:02d}-{identity}';folder.mkdir(parents=True)
                (folder/'plan.json').write_text(json.dumps({'id':identity}));return folder
            def send(identity):
                barrier.wait()
                try:return control.publish(5,identity,{},['unused'])
                except control.SlotBusyError:return None
            with patch.object(control,'RUN',root),patch.object(control,'_publish_locked',create):
                with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(send,['model-a','model-b']))
                admitted=[r for r in results if r is not None];self.assertEqual(len(admitted),1)
                self.assertEqual(len(list((root/'jobs').glob('*/plan.json'))),1)
                (admitted[0]/'retrieval.json').write_text('{}')
                other='model-b' if admitted[0].name.endswith('model-a') else 'model-a'
                self.assertTrue(control.publish(5,other,{},['unused']).exists())

if __name__=='__main__':unittest.main()
