"""Checkpoint-specific manual approval for the archived M2 development run."""
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).parent
SHA='6714170fb2cf5ba896be256c64de30031bd0d31ec82f6015cc6604f7f6cba874'
APPROVAL=ROOT/'m2-manual-release.json'
SCOPE={'checkpoint_step':36,'checkpoint_sha256':SHA,'split':'valid_seen',
       'episodes':92,'shards':46,'gpu':'MI308X'}
AUTHORIZATION='授权人工放行并提交 M² Step 36 的 46 个分片'


def released(training):
    if training['eligible']:
        return True
    if not APPROVAL.is_file():
        return False
    approval=json.loads(APPROVAL.read_text())
    return (approval['decision']=='user_authorized_after_training_curve_review'
            and approval['authorization']==AUTHORIZATION and approval['scope']==SCOPE
            and training['checkpoints']['36']['sha256']==SHA
            and approval['automatic_training_gate']==training['gate_checks'])


def record():
    training=json.loads((ROOT/'training-summary.json').read_text())
    checkpoint=training['checkpoints']['36']
    assert hashlib.sha256(Path(checkpoint['path']).read_bytes()).hexdigest()==checkpoint['sha256']==SHA
    steps=[json.loads(line) for line in (ROOT/'train-m2/w00/retrieved/output/smoke/steps.jsonl').read_text().splitlines()]
    assert [t['step'] for t in steps]==list(range(1,37))
    receipt={'scope':SCOPE,'decision':'user_authorized_after_training_curve_review','authorization':AUTHORIZATION,
             'automatic_training_gate':training['gate_checks'],'online_legal':training['online_legal'],
             'peak_gradient':training['peak_gradient'],'empty_completions':sum(t['empty_completions'] for t in steps),
             'last_four_wake_kl':training['last_four_wake_kl'],'last_four_dorm_kl':training['last_four_dorm_kl'],
             'tail_wake_by_step':{str(s['step']):s['loss_wake'] for s in steps[-4:]},
             'wake_mean_excluding_step35_diagnostic':mean(s['loss_wake'] for s in steps[-4:] if s['step']!=35),
             'last_step_legal':[steps[-1]['valid'],steps[-1]['samples']],
             'parent_rollback_bitwise_verified':checkpoint['rollback']['bitwise_verified']}
    APPROVAL.write_text(json.dumps(receipt,indent=2)+'\n')
    print('Recorded direct user authorization for archived Step 36',SHA,flush=True)


if __name__=='__main__':
    record()
