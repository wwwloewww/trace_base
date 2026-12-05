"""Compare the frozen text A+B control against the MI308X baseline."""
import json
from pathlib import Path
from summarize_diag_d2 import comparison
from trace_base.cli import load_config
from trace_base.student_protocol import inference_identity


def main():
    root=Path('runs/diag-d5/mi308x')
    design=json.loads(Path('reports/diag_d2_design.json').read_text())['episodes']
    expected={(str(r['task_id']),r['seed']) for r in design if r['configuration']=='D2-4'}
    config=load_config('configs/diag-d5-text-ab.toml')
    package_hash=inference_identity(config)['text_package_sha256']
    def read(name, text_hash):
        scores={};identity=None
        for path in (root/name/'d2-4/a').glob('diag-d2-*.json'):
            r=json.loads(path.read_text());t=r['trajectory'];key=(str(t['task_id']),t['seed'])
            if key in scores or key not in expected or t['split']!='validation':
                raise ValueError('invalid or duplicate development case')
            if t['benchmark_score'] not in (0,1) or r['episode']['evaluation'] is None:
                raise ValueError('unscored case cannot become a loss')
            current=t['producer_identity']
            if current['module_ids'] or current['use_prompt'] or current['text_package_sha256']!=text_hash:
                raise ValueError('wrong text control identity')
            if identity is not None and identity!=current:
                raise ValueError('mixed inference identities')
            identity=current;scores[key]=t['benchmark_score']
        if set(scores)!=expected or len(scores)!=60:
            raise ValueError(f'incomplete {name}: {len(scores)}/60')
        return scores,identity
    before,bare=read('baseline-results',None)
    after,text=read('text-ab-v1-results',package_hash)
    if {k:v for k,v in bare.items() if k!='text_package_sha256'}!={k:v for k,v in text.items() if k!='text_package_sha256'}:
        raise ValueError('text control changed other inference settings')
    result={'scope':'MI308X_text_A_plus_B_development_control','baseline_successes':sum(before.values()),
            'text_successes':sum(after.values()),'total':60,'package_sha256':package_hash,
            'paired':comparison(before,after,draws=100000,seed=20261203),
            'independent_test_accessed':False}
    output=root/'text-ab-summary.json'
    with output.open('x') as handle:json.dump(result,handle,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
