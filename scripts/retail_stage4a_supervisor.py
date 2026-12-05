"""Fork resident controllers after shared dependency preload to reduce Mac RAM."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path('runs/retail/stage4a_32b')
def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--workers-dir',choices=('root-workers','pool-v2-workers'),default='root-workers');args=parser.parse_args()
    os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
    os.environ['TAU2_DATA_DIR']=str(Path('work/upstream/tau2-bench/data').resolve())
    from trace_base.retail import Retail
    adapter=Retail('work/upstream/tau2-bench','manifests/retail_v1.json')
    from tau2.user.user_simulator import UserSimulator
    import retail_stage4a_controller
    from multiprocessing import get_context
    result=subprocess.run(['/usr/bin/security','find-generic-password','-s','trace-example-bailian','-a','example-user','-w'],capture_output=True,text=True)
    key=os.environ.get('DASHSCOPE_API_KEY') or (result.stdout.strip() if result.returncode==0 else None)
    assert key
    def work(folder):
        log=open(folder/'controller.log','ab',buffering=0)
        os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
        try:retail_stage4a_controller.main(folder,key)
        except Exception:
            import traceback
            traceback.print_exc();raise
    ctx=get_context('fork');children=[]
    for receipt in sorted((ROOT/args.workers_dir).glob('w*/receipt.json')):
        folder=receipt.parent
        if (folder/'controller-pid.json').exists():continue
        child=ctx.Process(target=work,args=(folder,));child.start()
        (folder/'controller-pid.json').write_text(json.dumps({'pid':child.pid,'supervisor_pid':os.getpid()}))
        children.append((folder,child))
    print('Active controllers',len(children),flush=True)
    results=[]
    for folder,child in children:
        child.join();results.append({'folder':str(folder),'pid':child.pid,'exitcode':child.exitcode})
    (ROOT/(args.workers_dir+'-controller-exits.json')).write_text(json.dumps(results,indent=2)+'\n')
    print('Controllers completed',len(results),flush=True)

if __name__=='__main__':main()
