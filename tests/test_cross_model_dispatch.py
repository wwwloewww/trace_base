"""Concurrent coordinators must never overwrite the fifth GPU's mailbox."""
import json,sys,tempfile,threading,time,unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import cross_model_control as control

class DispatchTests(unittest.TestCase):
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
