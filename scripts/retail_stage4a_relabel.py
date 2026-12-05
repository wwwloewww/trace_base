"""Repair missing labels from completed roots, without allocating a GPU."""
import argparse
import json
from pathlib import Path
import subprocess
from trace_base.providers import Bailian,Unpriced
from trace_base.reasoning_policy import role_options
from trace_base.storage import Store
from retail_stage4a_pools import label_report

ROOT=Path('runs/retail/stage4a_32b')
def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',nargs='+',required=True);a=p.parse_args()
    key=subprocess.check_output(['/usr/bin/security','find-generic-password','-s','trace-example-bailian','-a','example-user','-w'],text=True).strip()
    for name in a.workers:
        assert name.startswith('w') and '/' not in name
        folder=ROOT/'root-workers'/name;spec=json.loads((folder/'stage4a.json').read_text());config=spec['config']
        recovery=folder/'label-recovery';recovery.mkdir(exist_ok=True)
        store=Store(recovery/'controller.sqlite',config,mock=False);api=config['api']
        judge=Bailian(api['base_url'],key,api['judge'],Unpriced('authorized label recovery'),store,'candidates',timeout=1800,max_retries=2,default_input_token_limit=None,**role_options(config,'judge'))
        for row in spec['episodes']:
            report=json.loads((ROOT/'episodes'/row['split']/(row['episode_id']+'.json')).read_text())
            assert report['trajectory']['benchmark_score'] in (0,1)
            data=label_report(report,judge);print(row['episode_id'],'labeled turns',len(data['turns']),flush=True)
        (recovery/'completed.json').write_text(json.dumps({'episodes':[r['episode_id'] for r in spec['episodes']],'usage':store.usage()},indent=2)+'\n')
        store.db.close()

if __name__=='__main__':main()
