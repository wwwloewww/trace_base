"""Synthetic microbatch capacity/gradient check, never an experiment score."""
import time
import sys
from pathlib import Path

import torch

from .training import backbone_hash


def cuda_runtime_snapshot():
    available = torch.cuda.is_available()
    devices = []
    if available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            with torch.cuda.device(index):
                native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            devices.append({'index': index, 'name': properties.name,
                            'total_memory_bytes': properties.total_memory,
                            'compute_capability': [properties.major, properties.minor],
                            'multiprocessor_count': properties.multi_processor_count,
                            'native_bfloat16_supported': native_bf16})
    return {'python': list(sys.version_info[:3]), 'torch': torch.__version__,
            'torch_cuda_build': torch.version.cuda, 'cuda_available': available,
            'visible_devices': devices, 'scope': 'worker_visible_devices_not_allocation_or_billing'}


def check_training_capacity(model, token_ids, config, directory, *, identity, report_progress=None):
    settings = config['soft_prompt']
    limit = settings['max_sequence_length']
    if limit == 'model':
        limit = model.backbone.config.max_position_embeddings
    length = limit - len(model.prompt)
    if length < 2 or not token_ids or settings['micro_batch_size'] != 1:
        raise ValueError('invalid capacity-check inputs')
    if [name for name, p in model.named_parameters() if p.requires_grad] != ['prompt']:
        raise ValueError('only prompt may be trainable')
    device = model.prompt.device
    cuda = device.type == 'cuda'
    before = backbone_hash(model.backbone)
    initial_prompt = model.prompt.detach().clone()
    ids = torch.tensor([(token_ids * ((length + len(token_ids) - 1) // len(token_ids)))[:length]],
                       device=device, dtype=torch.long)
    labels = ids.clone()
    labels[:, 0] = -100
    mask = torch.ones_like(ids)
    optimizer = torch.optim.AdamW([model.prompt], lr=settings['learning_rate'],
                                  weight_decay=settings['weight_decay'])
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    model.train()
    loss = model(ids, mask, labels).loss
    if not torch.isfinite(loss):
        raise ValueError('nonfinite smoke loss')
    loss.backward()
    gradient = model.prompt.grad
    if gradient is None or not torch.isfinite(gradient).all() or gradient.abs().sum().item() == 0:
        raise ValueError('missing, zero or nonfinite prompt gradient')
    norm = torch.nn.utils.clip_grad_norm_([model.prompt], settings['gradient_clip'], error_if_nonfinite=True)
    optimizer.step()
    if not torch.isfinite(model.prompt).all() or torch.equal(initial_prompt, model.prompt):
        raise ValueError('prompt update failed')
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.monotonic() - started
    memory = None
    if cuda:
        free, total = torch.cuda.mem_get_info(device)
        memory = {'total_bytes': total, 'free_after_step_bytes': free,
                  'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                  'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}
        memory['headroom_passed'] = (
            memory['peak_reserved_bytes'] <= .85 * total and free >= .15 * total)
    if backbone_hash(model.backbone) != before:
        raise ValueError('frozen backbone changed')
    partial = {'scope': 'synthetic_single_microbatch_training_capacity_not_research_or_overfit',
               'stage': 'training_step_verified_reload_pending',
               'nonreentrant_gradient_checkpointing': model.checkpoint_training,
               'sequence_positions': length + len(model.prompt), 'loss': loss.item(),
               'gradient_norm': norm.item(), 'elapsed_seconds': elapsed,
               'input_tokens_per_second': length / elapsed,
               'backbone_sha256': before, 'backbone_unchanged': True,
               'prompt_reload_exact': False, 'cuda_memory': memory,
               'training_capacity_passed': False}
    if report_progress is not None:
        report_progress(partial)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'smoke-prompt.safetensors'
    trained = model.prompt.detach().clone()
    model.save_prompt(path, identity)
    with torch.no_grad():
        expected = model(ids[:, :8], mask[:, :8]).logits.detach()
        model.prompt.zero_()
        model.load_prompt(path, identity)
        actual = model(ids[:, :8], mask[:, :8]).logits.detach()
    if not torch.equal(trained, model.prompt) or not torch.equal(expected, actual):
        raise ValueError('prompt reload changed parameters or logits')
    return {'scope': 'synthetic_single_microbatch_training_capacity_not_research_or_overfit',
            'stage': 'reload_verified',
            'nonreentrant_gradient_checkpointing': model.checkpoint_training,
            'sequence_positions': length + len(model.prompt), 'loss': loss.item(),
            'gradient_norm': norm.item(), 'elapsed_seconds': elapsed,
            'input_tokens_per_second': length / elapsed,
            'backbone_sha256': before, 'backbone_unchanged': True,
            'prompt_reload_exact': True, 'cuda_memory': memory,
            'training_capacity_passed': bool(cuda and memory['headroom_passed']),
            'remaining_gates': ['online_inference_capacity_and_latency',
                                'four_training_trajectory_overfit', 'remote_api_connectivity']}
