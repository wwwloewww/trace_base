"""Four-trajectory training-chain diagnostic, never a generalization score."""
import math

import torch

from .storage import digest
from .training import PromptTrainer


def diagnostic_samples(dataset, batch_size):
    accepted = dataset['accepted']
    if dataset['length_admission']['protocol_revision_required']:
        raise ValueError('sequence length protocol requires revision before overfit')
    hashes = {row['trajectory_hash'] for row in accepted}
    if len(accepted) != 4 or len(hashes) != 4 or dataset['rejected']:
        raise ValueError('exactly four distinct admitted trajectories required')
    samples = dataset['samples']
    if not samples or {s['trajectory_hash'] for s in samples} != hashes:
        raise ValueError('every diagnostic trajectory must supply supervised turns')
    if batch_size <= 0:
        raise ValueError('positive batch size required')
    # Preserve the frozen global batch, even when four conversations yield
    # fewer than 16 assistant turns. Evaluation uses the original turns once.
    count = math.ceil(len(samples) / batch_size) * batch_size
    return [samples[i % len(samples)] for i in range(count)]


def teacher_forced_metrics(model, samples):
    """Token-weighted CE and next-token accuracy; not free-running success."""
    device = model.prompt.device
    loss_sum, correct, tokens = 0.0, 0, 0
    model.eval()
    with torch.no_grad():
        for sample in samples:
            ids = torch.tensor([sample['input_ids']], device=device)
            mask = torch.tensor([sample['attention_mask']], device=device)
            labels = torch.tensor([sample['labels']], device=device)
            output = model(ids, mask, labels)
            count = (labels[:, 1:] != -100).sum().item()
            if not count or not torch.isfinite(output.loss):
                raise ValueError('invalid diagnostic supervision or loss')
            # FrozenSoftPrompt exposes logits including inserted prompt tokens.
            # Align via its own insertion rule, which is shared with its loss.
            expanded_labels = model.prepare(ids, mask, labels)['labels']
            target = expanded_labels[:, 1:]
            selected = target != -100
            predictions = output.logits[:, :-1].argmax(dim=-1)
            correct += ((predictions == target) & selected).sum().item()
            loss_sum += output.loss.item() * count
            tokens += count
    return {'cross_entropy': loss_sum / tokens, 'next_token_accuracy': correct / tokens,
            'supervised_tokens': tokens}


def run_overfit(model, dataset, config, directory, *, identity, seed=17, steps=100):
    if type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError('diagnostic allows at most 100 updates')
    samples = diagnostic_samples(dataset, config['global_batch_size'])
    diagnostic_config = {**config, 'max_steps': steps, 'max_epochs': steps}
    before = teacher_forced_metrics(model, dataset['samples'])
    trainer = PromptTrainer(model, samples, diagnostic_config, directory,
        identity={**identity, 'kind': 'four_trajectory_diagnostic',
                  'dataset_hash': digest(dataset)}, seed=seed)
    training = trainer.run()
    after = teacher_forced_metrics(model, dataset['samples'])
    return {'kind': 'four_trajectory_diagnostic', 'mock': dataset['mock'],
            'identity': identity, 'dataset_hash': digest(dataset), 'training': training,
            'original_turns': len(dataset['samples']), 'training_turns': len(samples),
            'repeated_turns': len(samples) - len(dataset['samples']),
            'before': before, 'after': after,
            'training_loss_decreased': after['cross_entropy'] < before['cross_entropy'],
            'scope': 'teacher_forced_training_subset_only_not_generalization_or_online_success',
            'module_registered': False}
