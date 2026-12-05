"""Development-only checkpoint selection between resumable training segments."""
from dataclasses import dataclass, field


@dataclass
class DevCheckpointSelector:
    expected_cases: frozenset
    patience: int = 2
    history: list = field(default_factory=list)
    best_step: int | None = None
    best_successes: int = -1
    non_improving: int = 0

    def update(self, step, results, *, split, checkpoint_sha256):
        """Require the complete fixed development cohort before any decision.

        Results contain task_id, seed, success (bool), and infrastructure_error
        (bool). Execution failures must be repaired, not converted to losses.
        Ties keep the earlier checkpoint. This is model selection, not a claim
        of significant improvement on a held-out final benchmark.
        """
        if split != 'validation' or self.patience < 1 or not self.expected_cases:
            raise ValueError('fixed development cohort and positive patience required')
        if step < 1 or (self.history and step <= self.history[-1]['step']):
            raise ValueError('checkpoint steps must increase')
        if len(checkpoint_sha256)!=64 or any(c not in '0123456789abcdef' for c in checkpoint_sha256):
            raise ValueError('checkpoint content identity required')
        cases=[(str(r['task_id']),int(r['seed'])) for r in results]
        if len(cases)!=len(set(cases)) or set(cases)!=set(self.expected_cases):
            raise ValueError('incomplete, repeated, or changed development cohort')
        if any(type(r.get('success')) is not bool or r.get('infrastructure_error') is not False for r in results):
            raise ValueError('unresolved infrastructure or invalid success value')
        successes=sum(r['success'] for r in results)
        improved=successes>self.best_successes
        if improved:
            self.best_step,self.best_successes=step,successes
            self.non_improving=0
        else:
            self.non_improving+=1
        record={'step':step,'successes':successes,'total':len(results),
                'checkpoint_sha256':checkpoint_sha256,'improved':improved}
        self.history.append(record)
        return {'best_step':self.best_step,'best_successes':self.best_successes,
                'stop':self.non_improving>=self.patience,'record':record}
