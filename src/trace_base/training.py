"""Single-worker token-normalized soft-prompt SFT and atomic step checkpoints."""
import hashlib
import math
import os
from pathlib import Path

import torch

from .storage import digest


def backbone_hash(backbone):
    sha = hashlib.sha256()
    for name, tensor in backbone.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        sha.update(name.encode())
        sha.update(str((tuple(value.shape), value.dtype)).encode())
        sha.update(value.view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()


class PromptTrainer:
    def __init__(self, model, samples, config, directory, *, identity, seed):
        self.model, self.samples, self.config = model, samples, dict(config)
        self.prefix_plan = None
        if config.get('prefix_robust', False):
            if not model.system_header_ids or config.get('insertion_rule') != 'after_system_header':
                raise ValueError('prefix-robust training requires system-header insertion')
            from .prefix_robust import build_prefix_plan
            self.prefix_plan = build_prefix_plan(samples, header_length=len(model.system_header_ids),
                                                 bos_token_id=model.bos_token_id)
        self.directory, self.seed = Path(directory), seed
        self.batch = config['global_batch_size']
        self.micro_batch = config['micro_batch_size']
        self.micro_batch_profile = None
        if (self.batch <= 0 or type(self.micro_batch) is not int or self.micro_batch < 1
                or self.batch % self.micro_batch):
            raise ValueError('microbatch must be a positive divisor of global batch')
        self.steps_per_epoch = len(samples) // self.batch
        self.total_steps = min(config['max_steps'], config['max_epochs'] * self.steps_per_epoch)
        if self.total_steps <= 0:
            raise ValueError('not enough samples for a full global batch')
        for index, sample in enumerate(samples):
            extra = len(self.prefix_plan[index]['token_ids']) if self.prefix_plan else 0
            limit = config['max_sequence_length']
            if limit == 'model':
                limit = model.backbone.config.max_position_embeddings
            if len(sample['input_ids']) + len(model.prompt) + extra > limit:
                raise ValueError('training sample exceeds frozen context limit')
            if len(sample['input_ids']) != len(sample['labels']) or sample['labels'][0] != -100:
                raise ValueError('invalid causal labels')
            if not any(label != -100 for label in sample['labels'][1:]):
                raise ValueError('sample has no supervised tokens')
        if [n for n, p in model.named_parameters() if p.requires_grad] != ['prompt']:
            raise ValueError('only the soft prompt may be trainable')
        self.initial_backbone_hash = backbone_hash(model.backbone)
        self.identity = digest({'protocol': 1, 'identity': identity, 'samples': samples,
            'config': config, 'seed': seed, 'backbone_hash': self.initial_backbone_hash,
            **({'prefix_plan_hash': digest(self.prefix_plan)} if self.prefix_plan is not None else {}),
            'initial_prompt_hash': hashlib.sha256(model.prompt.detach().cpu().numpy().tobytes()).hexdigest()})
        self.optimizer = torch.optim.AdamW([model.prompt], lr=config['learning_rate'],
                                          weight_decay=config['weight_decay'])
        self.step, self.history = 0, []
        self.directory.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.directory / 'state.pt'

    def load(self):
        if not self.checkpoint.exists():
            return
        state = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        if state['identity'] != self.identity:
            raise ValueError('training checkpoint identity mismatch')
        if state['prompt'].shape != self.model.prompt.shape or not torch.isfinite(state['prompt']).all():
            raise ValueError('invalid checkpoint prompt')
        with torch.no_grad():
            self.model.prompt.copy_(state['prompt'].to(self.model.prompt.device))
        self.optimizer.load_state_dict(state['optimizer'])
        self.step, self.history = state['step'], state['history']
        self.micro_batch = state.get('effective_micro_batch_size', self.micro_batch)
        self.micro_batch_profile = state.get('micro_batch_profile')
        if not 0 <= self.step <= self.total_steps or len(self.history) != self.step:
            raise ValueError('invalid checkpoint progress')

    def save(self):
        state = {'identity': self.identity, 'step': self.step, 'history': self.history,
                 'prompt': self.model.prompt.detach().cpu(), 'optimizer': self.optimizer.state_dict(),
                 'effective_micro_batch_size': self.micro_batch, 'micro_batch_profile': self.micro_batch_profile}
        temporary = self.directory / 'state.pt.pending'
        with temporary.open('wb') as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.checkpoint)
        directory_fd = os.open(self.directory, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def batch_indices(self, step):
        epoch, offset = divmod(step, self.steps_per_epoch)
        generator = torch.Generator().manual_seed(self.seed + epoch)
        order = torch.randperm(len(self.samples), generator=generator).tolist()
        return order[offset * self.batch:(offset + 1) * self.batch]

    def learning_rate(self):
        warmup = max(1, math.ceil(self.total_steps * self.config['warmup_ratio']))
        if self.step < warmup:
            scale = (self.step + 1) / warmup
        else:
            progress = (self.step - warmup) / max(1, self.total_steps - warmup - 1)
            floor = self.config['min_lr_ratio']
            scale = floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
        return self.config['learning_rate'] * scale

    def microbatch_loss(self, indices, total_tokens):
        from torch.nn.utils.rnn import pad_sequence
        device = self.model.prompt.device
        def collate(key, padding):
            return pad_sequence([torch.tensor(self.samples[i][key], dtype=torch.long, device=device)
                                 for i in indices], batch_first=True, padding_value=padding)
        ids, labels, mask = collate('input_ids', 0), collate('labels', -100), collate('attention_mask', 0)
        kwargs = {}
        if self.prefix_plan is not None:
            kwargs['prefix_token_ids'] = [torch.tensor(self.prefix_plan[i]['token_ids'],
                dtype=torch.long, device=device) for i in indices]
        count = (labels[:, 1:] != -100).sum().item()
        return self.model(ids, mask, labels, **kwargs).loss * (count / total_tokens)

    def profile_microbatches(self):
        """Measure actual longest training samples without updating parameters."""
        import gc
        import time
        if self.model.prompt.device.type != 'cuda':
            raise ValueError('microbatch profiling requires CUDA')
        device = self.model.prompt.device
        requested = self.micro_batch
        # Same examples and supervised-token normalization for every candidate.
        longest = sorted(range(len(self.samples)), key=lambda i:
            len(self.samples[i]['input_ids']) + (len(self.prefix_plan[i]['token_ids']) if self.prefix_plan else 0),
            reverse=True)[:requested]
        tokens = sum(sum(t != -100 for t in self.samples[i]['labels'][1:]) for i in longest)
        candidates = [n for n in (1, 2, 4, 8, 16) if n <= requested and requested % n == 0]
        records = []
        for size in candidates:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                durations = []
                for repeat in range(2):
                    self.optimizer.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(device)
                    start = time.monotonic()
                    for offset in range(0, len(longest), size):
                        loss = self.microbatch_loss(longest[offset:offset+size], tokens)
                        if not torch.isfinite(loss):
                            raise ValueError('nonfinite profiling loss')
                        loss.backward()
                        del loss
                    torch.cuda.synchronize(device)
                    durations.append(time.monotonic() - start)
                records.append({'micro_batch_size': size, 'status': 'ok',
                    'measured_seconds': durations[-1], 'warmup_seconds': durations[0],
                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)})
            except torch.cuda.OutOfMemoryError:
                records.append({'micro_batch_size': size, 'status': 'out_of_memory'})
            finally:
                loss = None
                self.optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
        successful = [r for r in records if r['status'] == 'ok']
        if not successful:
            raise ValueError('all microbatch sizes failed on longest training samples')
        self.micro_batch = min(successful, key=lambda r: r['measured_seconds'])['micro_batch_size']
        self.micro_batch_profile = {'requested': requested, 'selected': self.micro_batch,
            'sample_indices': longest, 'records': records, 'gpu_name': torch.cuda.get_device_name(device),
            'total_memory_bytes': torch.cuda.get_device_properties(device).total_memory}
        import json
        (self.directory / 'microbatch-profile.json').write_text(json.dumps(self.micro_batch_profile, indent=2))
        print(json.dumps({'microbatch_profile': self.micro_batch_profile}), flush=True)

    def run(self, *, stop_after=None):
        # One writer per run directory. Native/GPU parallel experiments use
        # independent run directories; distributed training is a separate gate.
        import fcntl
        with (self.directory / 'train.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.load()
            target = self.total_steps if stop_after is None else min(stop_after, self.total_steps)
            self.model.train()
            device = self.model.prompt.device
            if self.config.get('profile_micro_batch') and self.micro_batch_profile is None:
                self.profile_microbatches()
            while self.step < target:
                indices = self.batch_indices(self.step)
                total_tokens = sum(sum(t != -100 for t in self.samples[i]['labels'][1:]) for i in indices)
                self.optimizer.zero_grad(set_to_none=True)
                lr = self.learning_rate()
                for group in self.optimizer.param_groups:
                    group['lr'] = lr
                loss_value = 0.0
                for offset in range(0, len(indices), self.micro_batch):
                    loss = self.microbatch_loss(indices[offset:offset+self.micro_batch], total_tokens)
                    if not torch.isfinite(loss):
                        raise ValueError('nonfinite training loss')
                    loss.backward()
                    loss_value += loss.item()
                    del loss
                gradient = self.model.prompt.grad
                if gradient is None or not torch.isfinite(gradient).all() or gradient.abs().sum() == 0:
                    raise ValueError('missing, nonfinite or zero prompt gradient')
                norm = torch.nn.utils.clip_grad_norm_([self.model.prompt], self.config['gradient_clip'], error_if_nonfinite=True)
                self.optimizer.step()
                if not torch.isfinite(self.model.prompt).all():
                    raise ValueError('nonfinite prompt after optimizer update')
                self.step += 1
                self.history.append({'step': self.step, 'loss': loss_value, 'learning_rate': lr,
                                     'gradient_norm': norm.item(), 'supervised_tokens': total_tokens,
                                     'sample_indices': indices})
                self.save()
            if backbone_hash(self.model.backbone) != self.initial_backbone_hash:
                raise ValueError('frozen backbone changed')
            result = {'step': self.step, 'total_steps': self.total_steps,
                    'complete': self.step == self.total_steps, 'history': self.history,
                    'drop_last_per_epoch': len(self.samples) % self.batch,
                    'backbone_hash': self.initial_backbone_hash, 'identity': self.identity}
            if self.prefix_plan is not None:
                result['prefix_robust'] = {'plan_hash': digest(self.prefix_plan),
                    'augmented_samples': sum(bool(p['token_ids']) for p in self.prefix_plan),
                    'total_samples': len(self.samples), 'prefix_lengths': [len(p['token_ids']) for p in self.prefix_plan],
                    'donor_hashes': [p['donor_hashes'] for p in self.prefix_plan]}
            if self.micro_batch_profile is not None:
                result['micro_batch_profile'] = self.micro_batch_profile
            return result
