"""Verified offline student loading; an expected manifest is not a ready model."""
import hashlib
import json
from pathlib import Path

from .soft_prompt import FrozenSoftPrompt
from .tokenization import load_student_tokenizer


def sha256_file(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def verify_weights(directory, expected_path, verified_path):
    root = Path(directory)
    expected = json.loads(Path(expected_path).read_text())
    verified = json.loads(Path(verified_path).read_text())
    if verified.get('status') != 'all_local_shards_verified_against_official_sha256':
        raise ValueError('weight preparation has not completed')
    for field in ('model_id', 'revision', 'files'):
        if not expected.get(field) or expected[field] != verified.get(field):
            raise ValueError('expected and verified weight identity mismatch')
    if not expected['files']:
        raise ValueError('no weight shards')
    for name, entry in expected['files'].items():
        if Path(name).name != name or not name.endswith('.safetensors'):
            raise ValueError('invalid shard path')
        path = root / name
        if path.stat().st_size != entry['size'] or sha256_file(path) != entry['sha256']:
            raise ValueError('weight integrity mismatch: ' + name)
    index_path = root / 'model.safetensors.index.json'
    if sha256_file(index_path) != verified['index_sha256']:
        raise ValueError('weight index hash mismatch')
    index = json.loads(index_path.read_text())['weight_map']
    if set(index.values()) != set(expected['files']) or len(index) != verified['tensor_count']:
        raise ValueError('weight index coverage mismatch')
    from safetensors import safe_open
    actual = {}
    for name in expected['files']:
        with safe_open(root / name, framework='pt', device='cpu') as handle:
            for key in handle.keys():
                if key in actual:
                    raise ValueError('duplicate tensor')
                actual[key] = name
    if index != actual:
        raise ValueError('weight index does not match tensor headers')
    return verified


def load_student(config, directory, *, expected_path='manifests/student_weights_expected.json',
                 verified_path='manifests/student_weights.json',
                 tokenizer_manifest='manifests/student_tokenizer.json', seed=17, device='cuda:0'):
    import torch
    from transformers import AutoModelForCausalLM
    student = config['student']
    token_manifest = json.loads(Path(tokenizer_manifest).read_text())
    if token_manifest['model_id'] != student['model_id'] or token_manifest['revision'] != student['tokenizer_revision']:
        raise ValueError('tokenizer identity differs from frozen configuration')
    from .student_protocol import inference_options
    inference_options(config)
    if student['revision'] != student['tokenizer_revision']:
        raise ValueError('student and tokenizer revisions/mode must match frozen protocol')
    if student['dtype'] != 'bfloat16':
        raise ValueError('pilot requires bfloat16 backbone')
    weights = verify_weights(directory, expected_path, verified_path)
    if weights['model_id'] != student['model_id'] or weights['revision'] != student['revision']:
        raise ValueError('weight identity differs from frozen configuration')
    tokenizer = load_student_tokenizer(directory, tokenizer_manifest)
    model_config = json.loads((Path(directory) / 'config.json').read_text())
    if model_config['hidden_size'] != config['soft_prompt']['embedding_dimension']:
        raise ValueError('student embedding dimension mismatch')
    selected = torch.device(device)
    if selected.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError('real pilot model loading requires a validated CUDA worker')
    with torch.cuda.device(selected):
        if not torch.cuda.is_bf16_supported():
            raise ValueError('worker does not support the frozen BF16 protocol')
        backbone = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True,
            trust_remote_code=False, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
        backbone.to(selected)
    insertion = config['soft_prompt'].get('insertion_rule', 'after_bos_before_first_message')
    if insertion not in ('after_bos_before_first_message', 'after_system_header'):
        raise ValueError('unknown soft prompt insertion rule')
    header = tokenizer.encode('<|im_start|>system\n', add_special_tokens=False) if insertion == 'after_system_header' else None
    model = FrozenSoftPrompt(backbone, config['soft_prompt']['length'], seed=seed,
        special_token_ids=tokenizer.all_special_ids, bos_token_id=backbone.config.bos_token_id,
        system_header_ids=header)
    model.enable_gradient_checkpointing()
    return model, tokenizer, weights
