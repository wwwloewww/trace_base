"""Load a completed candidate prompt for evaluation, without registering a module."""
import json
import copy
from pathlib import Path

from .storage import digest
from .student_assets import sha256_file


def validate_candidate_report(prompt_path, report_path, config, weights):
    report = json.loads(Path(report_path).read_text())
    if report.get('kind') == 'candidate_prompt_composition':
        modules = report.get('modules', [])
        if (len(modules) != 2 or len(set(modules)) != len(modules)
                or report.get('config_hash') != digest(config)
                or report.get('weights_hash') != digest(weights)
                or report.get('prompt_sha256') != sha256_file(prompt_path)):
            raise ValueError('incompatible composed prompt')
        identity = {k: report[k] for k in ('kind', 'modules', 'config_hash', 'weights_hash')}
        artifact_id = digest(identity)
        if report.get('artifact_identity') != artifact_id:
            raise ValueError('composition order identity mismatch')
        return artifact_id
    training_config = copy.deepcopy(config)
    source_api = training_config.get('evaluation', {}).pop('prompt_training_api', None)
    if source_api is not None:
        allowed = {'judge', 'reasoning_policy'}
        current_api = training_config['api']
        if not isinstance(source_api, dict) or any(current_api.get(k) != source_api.get(k)
                for k in set(current_api) | set(source_api) if k not in allowed):
            raise ValueError('evaluation API override changed non-evaluation settings')
        training_config['api'] = source_api
    source_context = training_config.get('evaluation', {}).pop('prompt_training_context', None)
    if source_context is not None:
        if (config['student'].get('max_context') != 'model'
                or config['soft_prompt'].get('max_sequence_length') != 'model'
                or type(source_context) is not int or source_context <= 0):
            raise ValueError('invalid explicit training context provenance')
        training_config['student']['max_context'] = source_context
        training_config['soft_prompt']['max_sequence_length'] = source_context
    if (report.get('config_hash') != digest(training_config)
            or report.get('weights_hash') != digest(weights)
            or report.get('kind') != 'candidate_prompt_not_registered_module'
            or report.get('training', {}).get('complete') is not True):
        raise ValueError('completed training artifact for this student/config required')
    identity = {key: report[key] for key in (
        'dataset_hash', 'package_hash', 'config_hash', 'weights_hash', 'seed', 'kind')}
    artifact_id = digest({**identity, 'training_identity': report['training']['identity']})
    if (report.get('artifact_identity') != artifact_id
            or report.get('prompt_sha256') != sha256_file(prompt_path)):
        raise ValueError('training prompt artifact identity or bytes mismatch')
    return artifact_id


def load_candidate_prompt(model, prompt_path, report_path, config, weights):
    artifact_id = validate_candidate_report(prompt_path, report_path, config, weights)
    report = json.loads(Path(report_path).read_text())
    if report.get('kind') == 'candidate_prompt_composition':
        import torch
        describe_candidate_prompt(Path(prompt_path).parent, config, weights)
        model.prompt = torch.nn.Parameter(torch.empty(
            config['soft_prompt']['length'] * len(report['modules']), model.prompt.shape[1],
            device=model.prompt.device, dtype=torch.float32), requires_grad=False)
    model.load_prompt(prompt_path, artifact_id)
    return artifact_id


def describe_candidate_prompt(directory, config, weights):
    """Validate a completed prompt on CPU before scheduling its CUDA evaluator."""
    import hashlib
    import torch
    from safetensors import safe_open
    root = Path(directory)
    prompt, report = root / 'prompt.safetensors', root / 'training-report.json'
    artifact_id = validate_candidate_report(prompt, report, config, weights)
    with safe_open(str(prompt), framework='pt', device='cpu') as handle:
        if (handle.metadata() != {'identity': artifact_id, 'format': 'trace-soft-prompt-v1'}
                or set(handle.keys()) != {'prompt'}):
            raise ValueError('candidate prompt serialization mismatch')
        tensor = handle.get_tensor('prompt')
    metadata = json.loads(report.read_text())
    count = len(metadata['modules']) if metadata.get('kind') == 'candidate_prompt_composition' else 1
    expected_shape = (config['soft_prompt']['length'] * count, config['soft_prompt']['embedding_dimension'])
    if (tuple(tensor.shape) != expected_shape or tensor.dtype != torch.float32
            or not torch.isfinite(tensor).all()):
        raise ValueError('candidate prompt shape or values mismatch')
    return {'artifact_id': artifact_id,
            'tensor_sha256': hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest(),
            'files': {p.name: {'sha256': sha256_file(p), 'size': p.stat().st_size}
                      for p in (prompt, report)}}


def compose_candidate_prompts(directories, output, config, weights):
    """Concatenate two independently completed candidates, preserving caller order."""
    import torch
    from safetensors.torch import load_file, save_file
    if len(directories) != 2:
        raise ValueError('current composition protocol requires exactly two modules')
    descriptors = [describe_candidate_prompt(p, config, weights) for p in directories]
    reports = [json.loads((Path(p) / 'training-report.json').read_text()) for p in directories]
    if any(r['kind'] != 'candidate_prompt_not_registered_module' for r in reports):
        raise ValueError('compose individual trained modules, not nested compositions')
    modules = [d['artifact_id'] for d in descriptors]
    if len(set(modules)) != len(modules):
        raise ValueError('duplicate prompt module')
    report = {'kind': 'candidate_prompt_composition', 'modules': modules,
              'config_hash': digest(config), 'weights_hash': digest(weights)}
    artifact_id = digest(report)
    tensors = [load_file(str(Path(p) / 'prompt.safetensors'))['prompt'] for p in directories]
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    prompt = root / 'prompt.safetensors'
    save_file({'prompt': torch.cat(tensors, dim=0).contiguous()}, str(prompt),
              metadata={'identity': artifact_id, 'format': 'trace-soft-prompt-v1'})
    report.update(artifact_identity=artifact_id, prompt_sha256=sha256_file(prompt),
                  source_reports=reports, module_registered=False)
    (root / 'training-report.json').write_text(json.dumps(report, indent=2) + '\n')
    return describe_candidate_prompt(root, config, weights)
