"""Offline D0-3: reconstruct admitted training turns, no API/GPU/test overlay."""
import json, sqlite3, math, statistics
from pathlib import Path
from trace_base.storage import digest
from trace_base.tokenization import load_student_tokenizer, assistant_turn_samples
from trace_base.retail import Retail
ROOT=Path(__file__).resolve().parents[1]

def quantiles(values):
 s=sorted(values)
 def q(p):
  x=(len(s)-1)*p;i=int(x);return s[i]+(s[min(i+1,len(s)-1)]-s[i])*(x-i)
 return {'count':len(s),'p50':q(.5),'p90':q(.9),'max':max(s)}

def main():
 out=ROOT/'reports';out.mkdir(exist_ok=True)
 tokenizer=load_student_tokenizer(ROOT/'work/student/Qwen3-8B',ROOT/'manifests/student_tokenizer.json')
 packages={}
 for v,p in [('v1','runs/kimi-from-qwen4-v1/package-a1-v1.json'),('v2','runs/qwen4-cspd-repair-dev-r2/package-v2.json')]:
  d=json.loads((ROOT/p).read_text());pretty=json.dumps(d,ensure_ascii=False,indent=2);compact=json.dumps(d,ensure_ascii=False,separators=(',',':'))
  packages[v]={'source':p,'hash':digest(d),'pretty_json_tokens':len(tokenizer.encode(pretty,add_special_tokens=False)),'compact_json_tokens':len(tokenizer.encode(compact,add_special_tokens=False)),'file_text_tokens':len(tokenizer.encode((ROOT/p).read_text(),add_special_tokens=False))}
 inp=ROOT/'runs/qwen4-cspd-repair-dev-r2/continuation/round-0003/training-inputs'
 admission=json.loads((inp/'admission.json').read_text());accepted={a['trajectory_hash'] for a in admission['accepted']}
 db=sqlite3.connect(f'file:{inp}/training.sqlite?mode=ro',uri=True)
 adapter=Retail(ROOT/'work/upstream/tau2-bench',ROOT/'manifests/retail_v1.json')
 lengths=[];input_lengths=[];supervised=[];rows=[];seen=set()
 for name,payload in db.execute("select name,payload from stages where name like 'episode:%:result'"):
  ep=json.loads(payload);h=digest(ep)
  if h not in accepted:continue
  assert ep['split']=='train_demo';seen.add(h);adapter.reset(ep['task_id'],ep['identity']['seed'],split='train_demo')
  samples=assistant_turn_samples(tokenizer,ep['student_system'],ep['messages'],adapter.visible_context()['tools'],prompt_length=384,max_length='model')
  errors=[i for i,m in enumerate(ep['messages']) if m.get('benchmark_tool_error') is True]
  after=sum(any(e<s['assistant_index'] for e in errors) for s in samples)
  immediate=sum(s['assistant_index']>0 and ep['messages'][s['assistant_index']-1].get('benchmark_tool_error') is True for s in samples)
  rows.append({'episode':name,'task_id':ep['task_id'],'samples':len(samples),'tool_error_count':len(errors),'turns_after_any_tool_error':after,'turns_immediately_after_tool_error':immediate})
  for s in samples:
   lengths.append(len(s['input_ids']));supervised.append(s['supervised_tokens']);input_lengths.append(len(s['input_ids'])-s['supervised_tokens'])
 assert seen==accepted and len(lengths)==admission['assistant_samples']
 curves={}
 for r in ['qwen4','qwen38','deepseek','kimi']:
  t=json.loads((ROOT/f'runs/{r}-cspd-repair-dev-r2/train-a100-cspd-s17-result/training/training-report.json').read_text())['training'];n=t['prefix_robust']['total_samples'];per=n//16;epochs={}
  for row in t['history']:epochs.setdefault((row['step']-1)//per+1,[]).append(row)
  curves[r]={'samples':n,'steps_per_full_epoch':per,'observed_epochs':[{'epoch':e,'steps':len(h),'partial':len(h)<per,'mean_loss':statistics.mean(x['loss'] for x in h),'max_gradient_norm':max(x['gradient_norm'] for x in h)} for e,h in epochs.items()],'gradient_peak':max(t['history'],key=lambda x:x['gradient_norm'])}
  curves[r]['gradient_peak']={k:v for k,v in curves[r]['gradient_peak'].items() if k in ['step','loss','gradient_norm']}
 report={'scope':'D0-3 offline admitted training evidence','packages':packages,'qwen4_training':{'accepted_trajectories':len(rows),'unique_tasks':len(set(x['task_id'] for x in rows)),'sequence_lengths_without_soft_prompt':quantiles(lengths),'input_context_lengths':quantiles(input_lengths),'supervised_token_sum':sum(supervised),'soft_prompt_fraction_128_over_sequence':quantiles([128/(n+128) for n in lengths]),'trajectories_with_tool_error':sum(x['tool_error_count']>0 for x in rows),'turns_after_any_tool_error':sum(x['turns_after_any_tool_error'] for x in rows),'turns_immediately_after_tool_error':sum(x['turns_immediately_after_tool_error'] for x in rows),'episodes':rows},'training_curves':curves,'limitations':['After-error turns occur in ultimately successful admitted trajectories; not proof each local error was correctly repaired.','Training loss curves cannot locate generalization overfitting without checkpoint development evaluations.','Epoch reconstructed using actual floor(samples/global_batch=16), not dividing total steps by ten; Kimi capped at 300 steps.']}
 (out/'diag_d0_training_structure.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k not in ['training_curves','qwen4_training']},ensure_ascii=False));print(json.dumps({k:v for k,v in report['qwen4_training'].items() if k!='episodes'}))
if __name__=='__main__':main()
