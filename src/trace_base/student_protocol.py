"""Shared diagnostic inference settings for submission, worker and controller."""
import hashlib
from pathlib import Path


def inference_options(config):
    student = config['student']
    thinking = student.get('enable_thinking', False)
    budget = student.get('max_new_tokens', 1024)
    if type(thinking) is not bool or type(budget) is not int or not 1 <= budget <= 8192:
        raise ValueError('invalid student inference settings')
    package_path = student.get('text_package_path')
    package_hash = student.get('text_package_sha256')
    if thinking or budget != 1024 or package_path is not None or package_hash is not None:
        if config.get('diagnostic', {}).get('stage') not in {'D2', 'D5'}:
            raise ValueError('extended inference requires the D2/D5 diagnostic protocol')
    package = None
    if package_path is not None:
        package = Path(package_path).read_text()
        if not package.strip() or hashlib.sha256(package.encode()).hexdigest() != package_hash:
            raise ValueError('diagnostic text package hash mismatch')
    elif package_hash is not None:
        raise ValueError('text package hash requires a package path')
    sampling = student.get('sampling')
    if config.get('diagnostic', {}).get('stage') in {'D2', 'D5'}:
        expected = {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20} if thinking else None
        if sampling != expected or budget != (4096 if thinking else 1024):
            raise ValueError('D2/D5 requires fixed sampling/thinking and hard output budgets')
    return dict(enable_thinking=thinking, max_new_tokens=budget, text_package=package, sampling=sampling)


def inference_identity(config):
    options = inference_options(config)
    identity = {'max_new_tokens': options['max_new_tokens']}
    if options['enable_thinking'] or options['text_package'] is not None:
        identity.update(enable_thinking=options['enable_thinking'],
            text_package_sha256=hashlib.sha256(options['text_package'].encode()).hexdigest()
                if options['text_package'] is not None else None)
    if config.get('diagnostic', {}).get('local_user_thinking'):
        identity['local_user_decoding'] = {'enable_thinking': True, 'max_new_tokens': config['diagnostic'].get('local_user_max_new_tokens', 2048)}
    if options["sampling"] is not None:
        identity.update(decoding="seeded_sampling", sampling=options["sampling"], sampling_seed_policy="task_seed_turn_v1")
    return identity
