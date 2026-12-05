"""Frozen native Qwen template with current-assistant-only supervision."""
import hashlib
import json
from pathlib import Path

from .contracts import validate_messages


def load_student_tokenizer(directory, manifest_path):
    from transformers import AutoTokenizer
    root = Path(directory)
    manifest = json.loads(Path(manifest_path).read_text())
    for filename, expected in manifest['files'].items():
        if hashlib.sha256((root / filename).read_bytes()).hexdigest() != expected:
            raise ValueError('student asset hash mismatch: ' + filename)
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    if hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != manifest['chat_template_sha256']:
        raise ValueError('chat template mismatch')
    return tokenizer


def render_context(tokenizer, messages, tools, *, enable_thinking=False):
    return tokenizer.apply_chat_template(messages, tools=tools or None, tokenize=False,
                                          add_generation_prompt=True, enable_thinking=enable_thinking)


def assistant_turn_samples(tokenizer, system, messages, tools, *, prompt_length=128, max_length=8192,
                           length_rejections=None):
    """Each sample ends at one assistant turn; future observations never enter it."""
    validate_messages(messages)
    samples = []
    for index, target in enumerate(messages):
        if target['role'] != 'assistant':
            continue
        # The opening greeting is supplied by the orchestrator, not the model.
        if index == 0:
            if target.get('content') != 'Hi! How can I help you today?' or target.get('tool_calls'):
                raise ValueError('unexpected initial assistant message; cannot assume fixed greeting')
            continue
        context = [{'role': 'system', 'content': system}] + messages[:index]
        prefix = render_context(tokenizer, context, tools)
        full = tokenizer.apply_chat_template(context + [target], tools=tools or None,
            tokenize=False, add_generation_prompt=False, enable_thinking=False)
        if not full.startswith(prefix):
            raise ValueError('native template changes the inference prefix for this target')
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        ids = tokenizer.encode(full, add_special_tokens=False)
        if ids[:len(prefix_ids)] != prefix_ids:
            raise ValueError('token boundary differs between generation context and target')
        if max_length != 'model' and len(ids) + prompt_length > max_length:
            if length_rejections is None:
                raise ValueError('assistant turn exceeds context; no silent truncation')
            length_rejections.append({'assistant_index': index, 'sequence_positions': len(ids) + prompt_length,
                                      'reason': 'exceeds_frozen_context_no_truncation'})
            continue
        if len(ids) == len(prefix_ids):
            raise ValueError('empty supervised target')
        samples.append({'assistant_index': index, 'input_ids': ids,
                        'attention_mask': [1] * len(ids),
                        'labels': [-100] * len(prefix_ids) + ids[len(prefix_ids):],
                        'supervised_tokens': len(ids) - len(prefix_ids)})
    return samples
