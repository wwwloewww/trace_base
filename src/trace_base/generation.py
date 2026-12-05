"""Greedy single-episode decoding with one prompt insertion and fresh per-turn cache."""
import json
import re

import torch

from .tokenization import render_context


@torch.no_grad()
def greedy_decode(model, input_ids, *, eos_token_ids, max_new_tokens=1024,
                  max_length=8192, use_prompt=True, observer=None, sampling=None, sampling_seed=None):
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError('generation requires one nonempty unpadded sequence')
    if max_new_tokens != 'model' and (type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 8192):
        raise ValueError('generation output cap must be between 1 and 8192')
    if not use_prompt and getattr(model,'carrier_type',None) == 'lora':
        raise ValueError('loaded LoRA cannot be labeled as bare student')
    prefix_length = 0
    if use_prompt:
        prefix_length = model.generation_prefix_length if hasattr(model,'generation_prefix_length') else len(model.prompt)
    total_input = input_ids.shape[1] + prefix_length
    native_limit = model.backbone.config.max_position_embeddings
    limit = native_limit if max_length == "model" else min(max_length, native_limit)
    if max_new_tokens == 'model':
        max_new_tokens = limit - total_input
    if max_new_tokens <= 0 or total_input + max_new_tokens > limit:
        raise ValueError('context plus output reservation exceeds limit')
    mask = torch.ones_like(input_ids)
    if use_prompt:
        prepared = model.prepare_generation(input_ids,mask) if hasattr(model,'prepare_generation') else model.prepare(input_ids, mask)
        prepared['use_cache'] = True
    else:
        prepared = {'input_ids': input_ids, 'attention_mask': mask,
                    'position_ids': mask.cumsum(-1) - 1, 'use_cache': True}
    generator = None
    if sampling is not None:
        if sampling != {"temperature": 0.6, "top_p": 0.95, "top_k": 20} or type(sampling_seed) is not int:
            raise ValueError("unsupported diagnostic sampling policy")
        generator = torch.Generator(device=input_ids.device).manual_seed(sampling_seed)
    generated = []
    stop = set(eos_token_ids)
    reason = 'length'
    model.backbone.eval()
    for step in range(max_new_tokens):
        output = model.backbone(**prepared)
        logits = output.logits[:, -1, :]
        if not torch.isfinite(logits).all():
            raise ValueError('nonfinite generation logits')
        if observer:
            try:
                observer(step, logits.detach(), output.past_key_values.get_seq_length())
            except Exception as exc:
                tail = generated[-256:]
                exc.generation_diagnostics = {
                    'generated_tokens': len(generated), 'recent_window_tokens': len(tail),
                    'recent_unique_tokens': len(set(tail)),
                    'repeated_last_32_tokens': len(tail) >= 64 and tail[-32:] == tail[-64:-32]}
                raise
        if sampling is None:
            next_token = logits.argmax(-1).reshape(1, 1)
        else:
            values, indices = torch.topk(logits.float() / sampling['temperature'],
                                         min(sampling['top_k'], logits.shape[-1]), dim=-1)
            probabilities = torch.softmax(values, dim=-1)
            remove = probabilities.cumsum(-1) - probabilities >= sampling['top_p']
            probabilities = probabilities.masked_fill(remove, 0)
            selected = torch.multinomial(probabilities, 1, generator=generator)
            next_token = indices.gather(-1, selected)
        token = next_token.item()
        generated.append(token)
        if token in stop:
            reason = 'stop'
            break
        sequence_length = total_input + len(generated)
        prepared = {'input_ids': next_token, 'past_key_values': output.past_key_values,
                    'attention_mask': input_ids.new_ones((1, sequence_length)),
                    'position_ids': input_ids.new_tensor([[sequence_length - 1]]),
                    'use_cache': True}
    return {'token_ids': generated, 'finish_reason': reason, 'input_positions': total_input}


def parse_student_action(text, *, call_id_prefix):
    """Parse native Qwen tool blocks, rejecting partial or mixed actions."""
    if not text.strip() or '<think>' in text or '</think>' in text:
        raise ValueError('empty or unexpected reasoning output')
    if '<tool_call>' not in text and '</tool_call>' not in text:
        return {'role': 'assistant', 'content': text}
    pattern = re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>', re.DOTALL)
    matches = list(pattern.finditer(text))
    if not matches or pattern.sub('', text).strip():
        raise ValueError('partial tool call or mixed speech/tool output')
    calls = []
    for index, match in enumerate(matches):
        data = json.loads(match.group(1))
        if not isinstance(data, dict) or set(data) != {'name', 'arguments'}:
            raise ValueError('invalid tool call fields')
        if not isinstance(data['name'], str) or not data['name'] or not isinstance(data['arguments'], dict):
            raise ValueError('invalid function name or arguments')
        calls.append({'id': f'{call_id_prefix}:{index}', 'type': 'function', 'function': {
            'name': data['name'], 'arguments': json.dumps(data['arguments'], ensure_ascii=False)}})
    return {'role': 'assistant', 'content': '', 'tool_calls': calls}


def split_thinking_completion(content, *, prompt_has_open_think):
    """Separate a single leading reasoning block; never infer an unfinished close."""
    if prompt_has_open_think:
        if '<think>' in content or content.count('</think>') != 1:
            raise ValueError('missing or malformed reasoning boundary')
        reasoning, action = content.split('</think>', 1)
        prefix = reasoning + '</think>'
    else:
        match = re.fullmatch(r'\s*<think>(.*?)</think>(.*)', content, re.DOTALL)
        if not match:
            raise ValueError('missing or malformed reasoning boundary')
        reasoning, action = match.groups()
        prefix = content[:len(content)-len(action)]
    if '<think>' in reasoning or '</think>' in reasoning or '<think>' in action or '</think>' in action:
        raise ValueError('multiple or nested reasoning blocks')
    if not action.strip():
        raise ValueError('empty action after reasoning')
    return prefix, action


def student_turn(model, tokenizer, messages, tools, *, call_id_prefix, use_prompt=True,
                 max_new_tokens=1024, max_length=8192, observer=None, enable_thinking=False, sampling=None, sampling_seed=None):
    text = render_context(tokenizer, messages, tools, enable_thinking=enable_thinking)
    ids = tokenizer.encode(text, add_special_tokens=False, return_tensors='pt')
    ids = ids.to(model.backbone.get_input_embeddings().weight.device)
    stop = model.backbone.generation_config.eos_token_id
    stop = [stop] if isinstance(stop, int) else list(stop or [])
    if tokenizer.eos_token_id not in stop:
        stop.append(tokenizer.eos_token_id)
    generated = greedy_decode(model, ids, eos_token_ids=stop,
                              max_new_tokens=max_new_tokens, max_length=max_length, use_prompt=use_prompt,
                              observer=observer, sampling=sampling, sampling_seed=sampling_seed)
    if generated['finish_reason'] != 'stop':
        exc = ValueError('truncated student action')
        tail = generated['token_ids'][-256:]
        exc.generation_diagnostics = {
            'generated_tokens': len(generated['token_ids']),
            'input_positions': generated['input_positions'],
            'finish_reason': generated['finish_reason'],
            'first_token_ids': generated['token_ids'][:128],
            'last_token_ids': generated['token_ids'][-128:],
            'recent_window_tokens': len(tail),
            'recent_unique_tokens': len(set(tail)),
            'repeated_last_32_tokens': len(tail) >= 64 and tail[-32:] == tail[-64:-32]}
        raise exc
    # Remove only the actual stop token; do not hide arbitrary special tokens.
    content = tokenizer.decode(generated['token_ids'][:-1], skip_special_tokens=False)
    try:
        if enable_thinking:
            _, content = split_thinking_completion(
                content, prompt_has_open_think=text.rstrip().endswith('<think>'))
            # Native closing tag is a single special token. Count original generated
            # token IDs up to it, without re-tokenizing text or exposing reasoning.
            boundary = tokenizer.encode('</think>', add_special_tokens=False)
            if len(boundary) != 1 or boundary[0] not in generated['token_ids'][:-1]:
                raise ValueError('unsupported native reasoning delimiter tokenization')
            generated['thinking_tokens_including_delimiter'] = generated['token_ids'].index(boundary[0]) + 1
            generated['enable_thinking'] = True
        action = parse_student_action(content, call_id_prefix=call_id_prefix)
    except (ValueError, KeyError, TypeError) as exc:
        # Private RPC diagnostics only; never insert failed output into dialogue.
        exc.generation_diagnostics = {
            'generated_tokens': len(generated['token_ids']),
            'input_positions': generated['input_positions'],
            'finish_reason': generated['finish_reason'],
            'generated_token_ids': list(generated['token_ids']),
            'parse_error_type': type(exc).__name__}
        raise
    return {'message': action,
            'generation': generated, 'use_prompt': use_prompt}
