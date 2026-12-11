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


def test_review_profile_serves_only_customer_reply_and_preserves_raw_generations(tmp_path):
    sys.path.insert(0,str(DRIVER.parent))
    from modern_tau2_user_contract import REVIEW_AUDIT_PROFILE_SHA
    source=tmp_path/'core.py';source.write_text('''
import json
class Models:
 def __init__(self):self.ready={};self.generations=[]
 def generate(self,role,messages,**kwargs):
  if role=='user_review':text=json.dumps({'reasoning':'needs escalation','draft_valid':False,'customer_reply':'Please transfer me.'})
  elif role=='simulator_audit':
   assert json.loads(messages[1]['content'])['transcript'][0]['speaker']=='customer'
   text='{}'
  else:text='###STOP###'
  r={'role':role,'model':'simulator','token_ids':[1,2],'text':text,'think_closed':True,'truncated':False};self.generations.append(r);return r
def main():
 model=Models();wire=[{'role':'system','content':'scenario'},{'role':'user','content':'agent'}]
 r=model.generate('user',wire)
 assert r['text']=='Please transfer me.' and model.generations[0]['text']=='###STOP###'
 assert 'customer_reply'in model.generations[1]['text'] and model.generations[1]['role']=='user_review'
 model.generate('simulator_audit',[{'role':'system','content':'old audit'},{'role':'user','content':json.dumps({'scenario':'scenario','messages':[{'role':'user','content':'reply'}]})}])
 print('PROFILE_OK')
''')
    env=dict(os.environ,TAU2_LOCAL_SPEC=json.dumps({'output':str(tmp_path),'user_profile':{'name':'review-audit-v3','sha256':REVIEW_AUDIT_PROFILE_SHA}}))
    result=subprocess.run([sys.executable,str(DRIVER),'--source',str(source)],env=env,text=True,capture_output=True,check=True)
    assert 'PROFILE_OK'in result.stdout and 'Please transfer me.'not in result.stdout


def test_malformed_review_is_journaled_before_parse_failure(tmp_path):
    sys.path.insert(0,str(DRIVER.parent))
    from modern_tau2_user_contract import REVIEW_AUDIT_PROFILE_SHA
    source=tmp_path/'core.py';source.write_text('''
class Models:
 def __init__(self):self.ready={}
 def generate(self,role,messages,**kwargs):return {'role':role,'model':'simulator','token_ids':[1],'text':'invalid private review','think_closed':True,'truncated':False}
def main():Models().generate('user',[{'role':'system','content':'scenario'}])
''')
    env=dict(os.environ,TAU2_LOCAL_SPEC=json.dumps({'output':str(tmp_path),'user_profile':{'name':'review-audit-v3','sha256':REVIEW_AUDIT_PROFILE_SHA}}))
    result=subprocess.run([sys.executable,str(DRIVER),'--source',str(source)],env=env,text=True,capture_output=True)
    assert result.returncode!=0 and 'invalid private review'not in result.stdout
    rows=[json.loads(l)for l in(tmp_path/'model-generations.jsonl').read_text().splitlines()]
    assert [r['result']['role']for r in rows]==['user','user_review']


def test_indexed_reflection_preserves_transcript_and_every_turn_prefix():
    import importlib.util
    import pytest

    spec=importlib.util.spec_from_file_location('tau2_cpu_driver_test',DRIVER)
    driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
    transcript=[{'role':'user','content':'request'},{'role':'assistant','content':'action'},
                {'role':'tool','content':'observation'}]
    turns=[{'turn':0,'before':transcript[:1],'generation':'first'},
           {'turn':1,'before':transcript,'generation':'second'}]
    original={'messages':transcript,'student_turns':turns,'official_train_criteria':{'reward':1}}
    wire=[{'role':'system','content':'Original prompt'},{'role':'user','content':json.dumps(original)}]
    compact=json.loads(driver.index_reflection_prefixes(wire)[1]['content'])
    for turn in compact['student_turns']:
        turn['before']=compact['messages'][:turn.pop('before_message_count')]
    assert compact==original
    original['student_turns'][1]['before']=[{'role':'tool','content':'different'}]
    wire[1]['content']=json.dumps(original)
    with pytest.raises(ValueError,match='not a prefix'):
        driver.index_reflection_prefixes(wire)


def test_reflection_proposal_rejects_previously_corrected_turn():
    import importlib.util
    import pytest

    spec=importlib.util.spec_from_file_location('tau2_cpu_driver_test',DRIVER)
    driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
    accepted='{"turn":10,"hindsight":"Use the newer observation","evidence":"tool"}'
    assert driver.parse_reflection_proposal(accepted,[10,11])['turn']==10
    assert driver.parse_reflection_proposal('{"turn":null}',[10,11])['turn'] is None
    with pytest.raises(ValueError,match='Invalid grounded relay trigger'):
        driver.parse_reflection_proposal(accepted,[11,12])
