"""Exercise two real optimization steps with an intervening checkpoint resume."""
import argparse,json,subprocess,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--carrier',choices=('soft_prompt','kv_prefix','lora'),required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 lr='.0001' if a.carrier=='lora' else '.003'
 cmd=[sys.executable,str(a.repo_dir/'scripts/train_d5_soft_prompt.py'),'--model-dir',str(a.model_dir),'--asset-manifest',str(a.repo_dir/'student-assets.json'),'--cache-index',str(a.repo_dir/'training-cache/index.json'),'--output-dir',str(a.output_dir/'adapter'),'--skill','A','--carrier',a.carrier,'--anchor-weight','1','--learning-rate',lr,'--weight-decay','.01','--max-steps','2','--batch-per-population','1','--microbatch','1','--backend','math','--gradient-checkpointing','--stop-after-steps','1']
 for expected in (1,2):
  subprocess.run(cmd,check=True)
  report=json.loads((a.output_dir/'adapter/training.json').read_text());assert report['completed_steps']==expected
  assert len(report['history'])==expected if 'history' in report else True
  (a.output_dir/f'step-{expected}.json').write_text(json.dumps(report,indent=2))
 (a.output_dir/'smoke-result.json').write_text(json.dumps({'status':'passed','carrier':a.carrier,'completed_steps':2,'resume_verified':True,'scope':'engineering_smoke_not_formal_training'}))
if __name__=='__main__':main()
