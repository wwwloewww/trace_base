import json,os,subprocess,sys
from pathlib import Path

DRIVER=Path(__file__).resolve().parents[1]/'scripts/modern_tau2_cpu_driver.py'


def test_driver_preserves_response_and_saves_private_journal(tmp_path):
    source=tmp_path/'core.py';source.write_text('''
import json,sys
RESPONSE={'role':'student','model':'student','token_ids':[2,3],'think_closed':True,'truncated':False,'text':'private fixture'}
class Models:
 def __init__(self):self.ready={'models':['student','simulator']}
 def generate(self,*args,**kwargs):return dict(RESPONSE)
def main():
 model=Models();r=model.generate('student',[{'role':'user','content':'fixture'}],seed=17)
 assert r==RESPONSE and sys.argv[1:]==['--sentinel','unchanged']
 print(json.dumps({'response_unchanged':True}))
''')
    env=dict(os.environ,TAU2_LOCAL_SPEC=json.dumps({'output':str(tmp_path)}))
    result=subprocess.run([sys.executable,str(DRIVER),'--source',str(source),'--sentinel','unchanged'],env=env,text=True,capture_output=True,check=True)
    assert 'response_unchanged'in result.stdout
    journal=json.loads((tmp_path/'model-generations.jsonl').read_text())
    assert journal['result']['token_ids']==[2,3]
    assert 'private fixture'not in result.stdout


def test_failed_initialization_cleans_only_its_child(tmp_path):
    marker=tmp_path/'terminated';source=tmp_path/'core.py';source.write_text('''
from pathlib import Path
class Process:
 def poll(self):return None
 def terminate(self):Path(MARKER).write_text('own child')
 def wait(self,timeout):pass
class Models:
 def __init__(self):self.process=Process();raise RuntimeError('startup fixture')
 def generate(self,*args,**kwargs):pass
def main():Models()
'''.replace('MARKER',repr(str(marker))))
    result=subprocess.run([sys.executable,str(DRIVER),'--source',str(source)],text=True,capture_output=True)
    assert result.returncode!=0 and marker.read_text()=='own child'
