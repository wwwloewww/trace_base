"""Summarize a complete MI308X development checkpoint, never partial scores."""
import argparse
import hashlib
import json
from pathlib import Path
from summarize_diag_d2 import comparison
from trace_base.checkpoint_selection import DevCheckpointSelector
from trace_base.storage import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result-root', type=Path, required=True)
    p.add_argument('--candidate-id', required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--step', type=int, required=True)
    p.add_argument('--previous', type=Path, action='append', default=[])
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    from safetensors import safe_open
    with safe_open(str(a.checkpoint), framework='numpy') as handle:
        meta = handle.metadata()
    if meta.get('format') != 'd5-adapter-v1':
        raise ValueError('D5 adapter checkpoint required')
    sha = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    descriptor = {'format':'d5-candidate-v1','carrier':meta['carrier'],
                  'components':[{'sha256':sha,'training_identity':meta['identity']}]}
    if digest(descriptor) != a.candidate_id:
        raise ValueError('checkpoint bytes do not match requested candidate')
    design = json.loads(Path('reports/diag_d2_design.json').read_text())['episodes']
    cohort = {(str(r['task_id']), r['seed']) for r in design if r['configuration'] == 'D2-4'}
    assert len(cohort) == 60

    def read(root, candidate):
        scores, records, identities = {}, [], []
        for path in sorted((root/'d2-4/a').glob('diag-d2-*.json')):
            report = json.loads(path.read_text()); t = report['trajectory']
            key = (str(t['task_id']), t['seed'])
            if key not in cohort or key in scores or t['split'] != 'validation':
                raise ValueError('changed or duplicated development cohort')
            if t['benchmark_score'] not in (0, 1) or report['episode']['evaluation'] is None:
                raise ValueError('unresolved evaluation; repair before comparison')
            identity = t['producer_identity']
            if identity['module_ids'] != ([candidate] if candidate else []):
                raise ValueError('candidate artifact mismatch')
            if identities and identity != identities[0]:
                raise ValueError('mixed model identities in checkpoint results')
            identities.append(identity)
            scores[key] = t['benchmark_score']
            records.append({'task_id':key[0], 'seed':key[1],
                            'success':bool(scores[key]), 'infrastructure_error':False})
        if set(scores) != cohort:
            raise ValueError(f'incomplete checkpoint: {len(scores)}/60')
        return scores, records, identities[0]

    baseline, _, bare_id = read(Path('runs/diag-d5/mi308x/baseline-results'), None)
    candidate, records, candidate_id = read(a.result_root, a.candidate_id)
    for field in ('model_id','revision','weight_manifest_hash','template_sha256','decoding',
                  'max_new_tokens','max_context','enable_thinking','sampling','sampling_seed_policy',
                  'text_package_sha256'):
        if bare_id.get(field) != candidate_id.get(field):
            raise ValueError('baseline inference protocol mismatch: '+field)
    selector = DevCheckpointSelector(frozenset(cohort), patience=2)
    for path in a.previous:
        previous = json.loads(path.read_text())
        if previous['training_identity'] != meta['identity']:
            raise ValueError('cannot select across distinct training configurations')
        selector.update(previous['step'], previous['selection_records'], split='validation',
                        checkpoint_sha256=previous['checkpoint_sha256'])
    decision = selector.update(a.step, records, split='validation', checkpoint_sha256=sha)
    summary = {'scope':'development_checkpoint_selection_not_independent_test',
               'step':a.step,'candidate_id':a.candidate_id,'checkpoint_sha256':sha,
               'training_identity':meta['identity'],
               'successes':sum(candidate.values()),'total':60,'baseline_successes':sum(baseline.values()),
               'paired':comparison(baseline,candidate,draws=100000,seed=20261203),
               'selection_records':records,'selection':decision}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as handle:
        json.dump(summary,handle,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in summary.items() if k!='selection_records'}))


if __name__ == '__main__':
    main()
