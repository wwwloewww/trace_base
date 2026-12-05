"""Local frozen student as an episode actor; no API transport or expert package."""
import hashlib
import re

import torch

from .call_limits import active_limit
from .generation import student_turn
from .providers import ProviderError


class StudentActor:
    supports_attempt_limits = True

    def __init__(self, model, tokenizer, *, model_id, revision, weight_manifest_hash,
                 module_ids=(), use_prompt=True, mock=False, max_context=8192,
                 enable_thinking=False, max_new_tokens=1024, text_package=None, sampling=None):
        if type(enable_thinking) is not bool:
            raise ValueError('student thinking must be boolean')
        if not (enable_thinking and max_new_tokens == 'model') and (type(max_new_tokens) is not int or not 1 <= max_new_tokens <= (8192 if enable_thinking else 2048)):
            raise ValueError('unsupported student output budget')
        if text_package is not None and (not isinstance(text_package, str) or not text_package.strip()):
            raise ValueError('text package must be nonempty text')
        self.enable_thinking, self.max_new_tokens = enable_thinking, max_new_tokens
        self.sampling = sampling
        self.text_package = text_package
        if max_context != "model" and (type(max_context) is not int or max_context <= 0):
            raise ValueError('unsupported student context protocol')
        self.max_context = max_context
        if use_prompt and not module_ids:
            raise ValueError('enabled prompt requires a module identity')
        if not use_prompt and module_ids:
            raise ValueError('bare student cannot claim active modules')
        self.student, self.tokenizer = model, tokenizer
        self.model, self.revision, self.weight_manifest_hash = model_id, revision, weight_manifest_hash
        self.module_ids, self.use_prompt, self.mock = list(module_ids), use_prompt, mock

    @property
    def identity(self):
        prompt_hash = None
        carrier = getattr(self.student,'carrier_type',None)
        if self.use_prompt:
            if carrier is None:
                prompt_hash = hashlib.sha256(self.student.prompt.detach().cpu().numpy().tobytes()).hexdigest()
            else:
                digest = hashlib.sha256()
                for name,tensor in sorted(self.student.adapter_state().items()):
                    value = tensor.detach().cpu().contiguous()
                    digest.update(name.encode())
                    digest.update(str((tuple(value.shape),value.dtype)).encode())
                    digest.update(value.view(torch.uint8).numpy().tobytes())
                prompt_hash = digest.hexdigest()
        identity = {'model_id': self.model, 'revision': self.revision,
                'weight_manifest_hash': self.weight_manifest_hash, 'module_ids': self.module_ids,
                'use_prompt': self.use_prompt, 'prompt_sha256': prompt_hash,
                'template_sha256': hashlib.sha256(self.tokenizer.chat_template.encode()).hexdigest(),
                'decoding': 'greedy', 'max_new_tokens': self.max_new_tokens, 'max_context': self.max_context}
        # Preserve historical D1 identities exactly for existing workers.
        if carrier is not None:
            identity['carrier'] = carrier
        if self.enable_thinking or self.text_package is not None:
            identity.update(enable_thinking=self.enable_thinking,
                text_package_sha256=hashlib.sha256(self.text_package.encode()).hexdigest()
                    if self.text_package is not None else None)
        if self.sampling is not None:
            identity.update(decoding="seeded_sampling", sampling=self.sampling, sampling_seed_policy="task_seed_turn_v1")
        return identity

    def complete(self, request_id, messages, tools=None, **ignored_teacher_settings):
        scope = active_limit.get()
        if scope and not self.mock:
            scope[0].admit(scope[1])
        def check_deadline(*args):
            if scope:
                scope[0].remaining()
        student_messages = messages
        if self.text_package is not None:
            if not messages or messages[0].get('role') != 'system' or not isinstance(messages[0].get('content'), str):
                raise ValueError('text package requires a leading text system message')
            # Private input copy: do not insert the package in shared episode
            # history or expose it to the simulator/judge via mutation.
            student_messages = [{**messages[0], 'content': messages[0]['content'] +
                '\n\nAdditional operational guidance:\n' + self.text_package}, *messages[1:]]
        sampling_seed = None
        if self.sampling is not None:
            match = re.search(r'-t([^:]+)-s(\d+):agent:(\d+)$', request_id)
            if match is None:
                raise ValueError('sampling requires task-seed-turn request identity')
            sampling_seed = int.from_bytes(hashlib.sha256(':'.join(match.groups()).encode()).digest()[:8], 'big') % (2**63)
        try:
            value = student_turn(self.student, self.tokenizer, student_messages, tools or [],
                call_id_prefix=request_id, use_prompt=self.use_prompt, observer=check_deadline,
                max_length=self.max_context, enable_thinking=self.enable_thinking,
                max_new_tokens=self.max_new_tokens, sampling=self.sampling, sampling_seed=sampling_seed)
        except torch.cuda.OutOfMemoryError:
            raise ProviderError('student_gpu_out_of_memory') from None
        except ValueError as exc:
            if str(exc) == 'context plus output reservation exceeds limit':
                raise ProviderError('student_input_admission_exceeded') from None
            raise
        check_deadline()
        return {'choices': [{'message': value['message'], 'finish_reason': 'stop'}],
                'model': self.model, 'local_generation': value['generation']}
