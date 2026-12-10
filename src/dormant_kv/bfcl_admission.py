"""The user-approved main-four amendment; legacy BFCL/Planning keep their gates."""
import hashlib
from .benchmark_data import canonical

MAIN4_SPLIT_SHA = '76db9458f85227e8fcbac68822f052d8e3227ca8f4737c360d404818b5494177'
ORIGINAL_PROTOCOL_SHA = 'fcb658f18bfebd625da429ed7ccf12de1896ab695ca8929c04f11a0f8544c35a'
AMENDMENT = {
    'name': 'bfcl-main4-admission-v2-20261210',
    'authorization': 'User explicitly revised main-four R1/R2 admission on 2026-12-10',
    'split_sha256': MAIN4_SPLIT_SHA,
    'original_protocol_sha256': ORIGINAL_PROTOCOL_SHA,
    'role_counts': {'train_r1': 320, 'train_r2': 160, 'dev': 120, 'test': 200},
    'r1_minimum': 64, 'r1_target': [80, 160], 'r1_early_freeze': 120,
    'r1_maximum': 240, 'r1_low_pool_requires_all_three_passes': True,
    'r1_epochs_below_120': 2, 'r1_epochs_at_least_120': 1,
    'r2_minimum': 24, 'r2_epochs': 2,
    'r2_logical_batch': {'wake_r2': 2, 'wake_r1': 2, 'dorm_r1': 2, 'dorm_r2': 2},
    'reflection_seeds': [17, 100017, 200017], 'maximum_rollback_depth': 2,
    'seed': 17, 'wake_dorm_ratio': '1:1', 'm2_slots': 32,
    'm2_bitwise_rollback_exceptions': 0,
    'unchanged': ['role isolation', 'grading', 'nine final groups', 'paired statistics',
                  'decode and generation seeds', 'sealed test and Retail independent test'],
}
AMENDMENT_SHA = hashlib.sha256(canonical(AMENDMENT)).hexdigest()


def validate_amendment(value, *, split_sha=None):
    if value != AMENDMENT or (split_sha is not None and split_sha != MAIN4_SPLIT_SHA):
        raise PermissionError('Admission amendment is restricted to the frozen official main-four split')
    return value


def r1_epochs(count, through_pass, amendment):
    validate_amendment(amendment)
    if type(count) is not int or not 64 <= count <= 240 or type(through_pass) is not int or through_pass not in (0, 1, 2):
        raise PermissionError('R1 has not met the amended strict-wake admission')
    if count >= 120:
        return 1
    if through_pass != 2:
        raise PermissionError('64–119 wake requires all three complete reflection passes')
    return 2


def pool_schedule(manifest, *, benchmark):
    """Validate the embedded amendment and derive epochs; never trust a job override."""
    amendment = manifest.get('admission_amendment')
    if amendment is None:
        return None, 1, None
    if benchmark != 'bfcl':
        raise PermissionError('BFCL admission amendment cannot change another benchmark')
    if manifest.get('split_sha256') != MAIN4_SPLIT_SHA:
        raise PermissionError('Amended pool is missing its frozen main-four split binding')
    validate_amendment(amendment, split_sha=manifest['split_sha256'])
    if (manifest.get('admission_amendment_sha256') != AMENDMENT_SHA
            or manifest.get('protocol_sha256') != ORIGINAL_PROTOCOL_SHA
            or manifest.get('all_requested_passes_complete') is not True):
        raise PermissionError('Incomplete or unbound amended pool manifest')
    count = manifest['pools']['wake_r1']['rows']
    epochs = r1_epochs(count, manifest['r1_through_pass'], amendment)
    if manifest.get('r1_epochs') != epochs:
        raise PermissionError('R1 epochs differ from the count-dependent preregistration')
    if manifest.get('round')==2 and manifest.get('r2_epochs')!=2:
        raise PermissionError('Amended M2 must run exactly two R2-wake epochs')
    return amendment, epochs, 2


def validate_base_binding(gate, manifest):
    amendment, epochs, r2_epochs = pool_schedule(manifest, benchmark=manifest['benchmark'])
    if gate.get('admission_amendment') != amendment:
        raise PermissionError('Pool and base gate use different admission rules')
    if amendment and (gate.get('split_sha256') != MAIN4_SPLIT_SHA
            or gate.get('protocol_sha256') != ORIGINAL_PROTOCOL_SHA
            or gate.get('admission_amendment_sha256') != AMENDMENT_SHA
            or gate.get('thinking') is not True
            or gate.get('model_revision') != '40c069824f4251a91eefaf281ebe4c544efd3e18'):
        raise PermissionError('Amended main-four pool requires the admitted 14B Thinking base')
    return amendment, epochs, r2_epochs


def r2_minimum(benchmark, *, amendment=None, split_sha=None):
    if amendment is not None:
        if benchmark != 'bfcl':
            raise PermissionError('BFCL amendment cannot change another benchmark')
        validate_amendment(amendment, split_sha=split_sha)
        return 24
    return 40 if benchmark == 'bfcl' else 24
