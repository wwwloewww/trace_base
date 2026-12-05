"""Maximum-context cached decoding capacity; no task-performance claim."""
import time
import torch

from .generation import greedy_decode


def check_inference_capacity(model, token_ids, *, max_length=8192,
                             max_new_tokens=1024, report_progress=None):
    if not token_ids:
        raise ValueError('nonempty input tokens required')
    device = model.prompt.device
    cuda = device.type == 'cuda'
    rows = []
    for use_prompt in (False, True):
        length = max_length - max_new_tokens - (len(model.prompt) if use_prompt else 0)
        if length <= 0:
            raise ValueError('no room for inference input')
        ids = torch.tensor([(token_ids * ((length + len(token_ids) - 1) // len(token_ids)))[:length]],
                           dtype=torch.long, device=device)
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        first = None
        def observe(step, logits, cache_length):
            nonlocal first
            expected = max_length - max_new_tokens + step
            if cache_length != expected:
                raise ValueError('unexpected inference cache length')
            if first is None:
                if cuda:
                    torch.cuda.synchronize(device)
                first = time.monotonic() - started
        # Deliberately ignore EOS only in this stress test to exercise the full
        # output reservation. Production student_turn retains native stop tokens.
        result = greedy_decode(model, ids, eos_token_ids=[], max_new_tokens=max_new_tokens,
                               max_length=max_length, use_prompt=use_prompt, observer=observe)
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = time.monotonic() - started
        if len(result['token_ids']) != max_new_tokens or result['finish_reason'] != 'length':
            raise ValueError('incomplete decoding stress test')
        memory = None
        if cuda:
            free, total = torch.cuda.mem_get_info(device)
            peak = torch.cuda.max_memory_reserved(device)
            memory = {'total_bytes': total, 'free_after_decode_bytes': free,
                      'peak_reserved_bytes': peak,
                      'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                      'headroom_passed': peak <= .85 * total and free >= .15 * total}
        rows.append({'use_prompt': use_prompt, 'input_positions': result['input_positions'],
                     'generated_tokens': len(result['token_ids']), 'elapsed_seconds': elapsed,
                     'time_to_first_token_seconds': first, 'cuda_memory': memory})
        if report_progress:
            report_progress({'inference_cases': list(rows), 'inference_capacity_passed': False})
    return {'scope': 'synthetic_cached_decoding_capacity_not_online_task_validation',
            'inference_cases': rows,
            'inference_capacity_passed': bool(cuda and all(r['cuda_memory']['headroom_passed'] for r in rows)),
            'remaining_gates': ['native_online_task_execution', 'four_training_trajectory_overfit']}
