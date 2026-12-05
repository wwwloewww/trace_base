"""Deterministic input-side context augmentation inspired by CSPD.

Reference: UCSB-AI/CSPD, 2fa3eac591edbeb0552b0af5e5c712d99d76a3f7,
experiments/m2rl/train_sp.py (prefix_pool / PromptLayout).
Our small, admitted Retail pool excludes every example of the current task.
"""
import hashlib
import struct

from .storage import digest


def build_prefix_plan(samples, *, header_length, bos_token_id=None):
    donors = []
    for sample in samples:
        if not sample.get('task_id') or not sample.get('trajectory_hash'):
            raise ValueError('prefix donors require admitted training provenance')
        ids, labels = sample['input_ids'], sample['labels']
        end = next(i for i, label in enumerate(labels) if label != -100)
        start = header_length + int(bos_token_id is not None and ids[0] == bos_token_id)
        span = ids[start:end]
        if span:
            donors.append((sample['task_id'], span, digest(sample)))
    plan = []
    for sample in samples:
        active = [t for t, m in zip(sample['input_ids'], sample['attention_mask']) if m]
        hashed = int(hashlib.sha256(struct.pack('<' + 'q' * len(active), *active)).hexdigest(), 16)
        row = {'token_ids': [], 'donor_hashes': []}
        if hashed % 2:
            pool = [d for d in donors if d[0] != sample['task_id']]
            if not pool:
                raise ValueError('prefix training requires another admitted training task')
            length = 128 + (hashed // 2) % 129
            cursor = (hashed // 512) % len(pool)
            while len(row['token_ids']) < length:
                _, tokens, source = pool[cursor]
                row['token_ids'].extend(tokens)
                row['donor_hashes'].append(source)
                cursor = (cursor + 1) % len(pool)
            row['token_ids'] = row['token_ids'][:length]
        plan.append(row)
    return plan
