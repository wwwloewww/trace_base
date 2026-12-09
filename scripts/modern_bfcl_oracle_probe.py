import os,sys,json,copy
from pathlib import Path
base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
os.environ['BFCL_PROJECT_ROOT']=str(base/'runtime/bfcl');os.environ['TZ']='UTC';__import__('time').tzset()
sys.path[:0]=['/workspace/trace-base-closure-cuda/cross/modern',str(base/'vendor/bfcl-2026.3.23')]
from bfcl_env import official_grade
from benchmark_data import SealedTaskStore
root=base/'data/bfcl_v4_mt';manifest=json.loads((root/'bfcl_v4_mt_split.json').read_text());rows=SealedTaskStore(root,root/'bfcl_v4_mt_split.json').load('train_r1');by_id={r['task']['id']:r for r in rows}
result=[]
for category in manifest['strata']:
 for item in [x for x in manifest['roles']['train_r1'] if x['category']==category][:5]:
  row=by_id[item['id']];oracle=[[calls] if calls else [] for calls in row['answer']['ground_truth']];grade=official_grade(row['task'],row['answer'],oracle)
  result.append({'task_id':item['id'],'category':category,'oracle_passed':grade['valid'],'error_type':grade.get('error_type')})
out={'rows':result,'passed':all(x['oracle_passed'] for x in result),'train_only':True,'real_model_determinism':False,'paid_API_requests':0}
(Path(os.environ['TRACE_JOB_OUTPUT'])/'oracle-sanity-by-category.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'passed':out['passed'],'counts':{cat:sum(r['oracle_passed'] for r in result if r['category']==cat) for cat in manifest['strata']}}),flush=True)
