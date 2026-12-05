"""Data isolation and trajectory invariants shared by mock and real adapters."""
from typing import Protocol


class Benchmark(Protocol):
    def reset(self, task_id: str, seed: int) -> None: ...
    def visible_context(self) -> dict: ...
    def step(self, name: str, arguments: dict) -> dict: ...
    def evaluate(self) -> dict: ...


class Provider(Protocol):
    def complete(self, messages: list[dict], tools: list[dict]) -> dict: ...


def validate_splits(manifest: dict, *, protocol='held_out') -> None:
    required = {'train_diagnose', 'train_demo', 'validation', 'test'}
    if set(manifest) != required:
        raise ValueError('exactly four split pools required')
    for pool, tasks in manifest.items():
        if not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
            raise ValueError(f'invalid task IDs: {pool}')
        if len(tasks) != len(set(tasks)):
            raise ValueError(f'duplicate task IDs: {pool}')
    if protocol == 'same_task_full_retail_v1':
        tasks = set(manifest['train_demo'])
        if len(tasks) != 114 or any(set(ids) != tasks for ids in manifest.values()):
            raise ValueError('same-task Retail requires all 114 tasks in every role pool')
        return
    if protocol != 'held_out':
        raise ValueError('unknown data protocol')
    train = set(manifest['train_diagnose']) | set(manifest['train_demo'])
    val, test = set(manifest['validation']), set(manifest['test'])
    if train & (val | test) or val & test:
        raise ValueError('split leakage')


def visible_task(task: dict) -> dict:
    # Allowlist: evaluator state and simulator private state cannot leak by default.
    return {k: task[k] for k in ('task_id', 'instructions', 'tools')}


def validate_package(package: dict, training_ids: list[str]) -> None:
    for key in ('package_id', 'capability_id', 'expert_principles', 'decision_rules',
                'execution_procedure', 'pitfalls_and_recovery', 'observable_behavior_checks'):
        if not package.get(key):
            raise ValueError(f'empty package field: {key}')
    ids = package.get('matched_task_ids', [])
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(training_ids):
        raise ValueError('package task selection outside training pool or duplicated')


def validate_messages(messages: list[dict]) -> None:
    pending = set()
    seen = set()
    for message in messages:
        role = message.get('role')
        if role not in {'system', 'user', 'assistant', 'tool'}:
            raise ValueError('invalid role')
        if pending and role != 'tool':
            raise ValueError('missing tool response')
        if role == 'tool':
            call_id = message.get('tool_call_id')
            if call_id not in pending:
                raise ValueError('orphan or duplicate tool result')
            pending.remove(call_id)
        elif role == 'assistant':
            for call in message.get('tool_calls', []):
                call_id = call.get('id')
                if not call_id or call_id in seen:
                    raise ValueError('duplicate or empty tool call ID')
                seen.add(call_id)
                pending.add(call_id)
    if pending:
        raise ValueError('incomplete tool exchange')


def assistant_examples(messages: list[dict]) -> list[dict]:
    validate_messages(messages)
    return [{'context': messages[:i], 'target': message, 'supervise': 'target_assistant_only'}
            for i, message in enumerate(messages) if message['role'] == 'assistant']


def labels_from_target_mask(token_ids: list[int], target_mask: list[bool], prompt_length: int):
    if len(token_ids) != len(target_mask) or prompt_length < 0 or not any(target_mask):
        raise ValueError('invalid supervision mask')
    return [-100] * prompt_length + [t if m else -100 for t, m in zip(token_ids, target_mask)]
