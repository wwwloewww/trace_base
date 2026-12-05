"""GPU allocation reservations; worker time is never substituted for allocation time."""
from datetime import datetime
import math
import re
from zoneinfo import ZoneInfo


def settle_training_estimate(store, attempt_id, receipt, *, evidence):
    """Operational budget estimate, explicitly not allocation/billing evidence.

    Use terminal platform training windows plus ten minutes per job for setup
    and cleanup uncertainty. Pre-start failures also retain that buffer.
    Original reservations and status sources remain available for later billing.
    """
    key = 'gpu:' + attempt_id
    plan = store.stage(key + ':plan')
    job_id = receipt.get('modelTrainingJobId')
    if not plan or store.stage(key + ':receipt') != {'training_job_id': job_id}:
        raise ValueError('GPU receipt identity mismatch')
    if receipt.get('jobStatus') not in {'COMPLETED', 'FAILED', 'CANCELED', 'CANCELLED'} or not evidence:
        raise ValueError('terminal status evidence required')
    start, end = receipt.get('trainingStartTime'), receipt.get('trainingEndTime')
    duration = 0
    if start and end:
        def parse(value):
            stamp = datetime.fromisoformat(value)
            return stamp if stamp.tzinfo else stamp.replace(tzinfo=ZoneInfo('Asia/Shanghai'))
        duration = math.ceil((parse(end) - parse(start)).total_seconds())
        if duration < 0:
            raise ValueError('invalid training window')
    elif start or end or receipt['jobStatus'] == 'COMPLETED':
        raise ValueError('missing terminal training window')
    charge = plan['cards'] * (duration + 600)
    record = {'job_id': job_id, 'status': receipt['jobStatus'], 'training_start': start,
        'training_end': end, 'training_window_seconds': duration, 'buffer_seconds_per_card': 600,
        'estimated_gpu_seconds': charge, 'evidence': evidence,
        'scope': 'operational_budget_estimate_not_exact_allocation_or_billing'}
    store.save_stage(key + ':training_estimate', record, key + ':receipt')
    store.settle(key, {'gpu_seconds': charge})
    store.save_stage('accounting:gpu_estimate_policy', {
        'method': 'terminal_training_window_plus_600_seconds_per_card',
        'scope': 'estimates_not_billing; earlier reservation and status evidence retained',
        'basis': 'User directs prioritizing real experiments and removing excessive audit gates'})
    return record


def reserve_job(store, attempt_id, *, phase, cards, allocation_seconds, code_commit, gpu_type):
    if (not re.fullmatch(r'[a-zA-Z0-9_-]+', attempt_id)
            or type(cards) is not int or cards <= 0
            or type(allocation_seconds) is not int or allocation_seconds <= 0
            or not re.fullmatch(r'[0-9a-f]{40}', code_commit) or not gpu_type):
        raise ValueError('invalid GPU reservation identity')
    key = 'gpu:' + attempt_id
    # Reserve first. A crash between reservation and plan persistence remains
    # pending and requires reconciliation; this function never authorizes replay.
    store.reserve(key, phase, {'gpu_seconds': cards * allocation_seconds})
    plan = {'cards': cards, 'allocation_seconds': allocation_seconds,
            'code_commit': code_commit, 'gpu_type': gpu_type, 'phase': phase}
    store.save_stage(key + ':plan', plan)
    return plan


def bind_job(store, attempt_id, *, training_job_id):
    if type(training_job_id) is not int or training_job_id <= 0:
        raise ValueError('official training job ID required')
    key = 'gpu:' + attempt_id
    store.save_stage(key + ':receipt', {'training_job_id': training_job_id}, key + ':plan')


def reconcile_job(store, attempt_id, *, training_job_id, status, allocated_cards,
                  allocation_start, allocation_end, evidence):
    """Require externally verified allocation timestamps with explicit timezone.

    Task trainingStartTime/worker duration are insufficient unless the platform
    documents them as the allocation interval. Unknown timing stays reserved.
    `evidence` identifies the saved authoritative allocation receipt, not a log
    estimate. This does not establish monetary GPU charges.
    """
    key = 'gpu:' + attempt_id
    if store.stage(key + ':receipt') != {'training_job_id': training_job_id}:
        raise ValueError('GPU receipt identity mismatch')
    if status not in {'COMPLETED', 'FAILED', 'CANCELED', 'CANCELLED'}:
        raise ValueError('official terminal status required')
    if type(allocated_cards) is not int or allocated_cards <= 0 or not evidence:
        raise ValueError('verified allocation evidence required')
    start, end = datetime.fromisoformat(allocation_start), datetime.fromisoformat(allocation_end)
    if start.utcoffset() is None or end.utcoffset() is None or end <= start:
        raise ValueError('positive timezone-aware allocation interval required')
    actual = {'gpu_seconds': allocated_cards * math.ceil((end - start).total_seconds())}
    result = {'training_job_id': training_job_id, 'status': status,
              'allocated_cards': allocated_cards, 'allocation_start': allocation_start,
              'allocation_end': allocation_end, 'evidence': evidence, 'actual': actual}
    # Persist evidence first so a crash before settlement can replay exactly.
    store.save_stage(key + ':allocation', result, key + ':receipt')
    store.settle(key, actual)
    return result
