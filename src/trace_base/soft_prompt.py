"""Input-space soft prompts with a frozen causal backbone and explicit masks."""
import torch
from torch import nn
from safetensors.torch import load_file, save
from pathlib import Path


class FrozenSoftPrompt(nn.Module):
    def __init__(self, backbone, length, *, seed, special_token_ids=(), bos_token_id=None,
                 system_header_ids=None):
        super().__init__()
        if length <= 0:
            raise ValueError('positive prompt length required')
        self.backbone, self.bos_token_id = backbone, bos_token_id
        self.system_header_ids = tuple(system_header_ids or ())
        self.checkpoint_training = False
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        embedding = backbone.get_input_embeddings().weight
        excluded = set(special_token_ids)
        allowed = [i for i in range(embedding.shape[0]) if i not in excluded]
        if not allowed:
            raise ValueError('no non-special initialization tokens')
        generator = torch.Generator(device='cpu').manual_seed(seed)
        indices = torch.tensor(allowed)[torch.randint(len(allowed), (length,), generator=generator)]
        self.prompt = nn.Parameter(embedding.detach()[indices.to(embedding.device)].float().clone())

    def train(self, mode=True):
        super().train(mode)
        # Disable dropout in the frozen student without suppressing its autograd.
        self.backbone.eval()
        if self.checkpoint_training:
            from transformers.modeling_layers import GradientCheckpointingLayer
            # Qwen3's checkpoint dispatch is on decoder-layer __call__. Set
            # only those boundary flags: attention/dropout children stay eval.
            for layer in self.backbone.modules():
                if isinstance(layer, GradientCheckpointingLayer):
                    layer.training = mode
        return self

    def enable_gradient_checkpointing(self):
        from transformers.modeling_layers import GradientCheckpointingLayer
        if self.backbone.config.model_type != 'qwen3' or not any(
                isinstance(layer, GradientCheckpointingLayer) for layer in self.backbone.modules()):
            raise ValueError('checkpoint boundary implementation requires pinned Qwen3')
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.checkpoint_training = True
        self.train(self.training)

    def prepare(self, input_ids, attention_mask, labels=None, *, prefix_token_ids=None):
        if isinstance(prefix_token_ids, (list, tuple)):
            if labels is None or len(prefix_token_ids) != input_ids.shape[0]:
                raise ValueError('one training prefix per sample required')
            from torch.nn.utils.rnn import pad_sequence
            prepared = []
            for i, prefix in enumerate(prefix_token_ids):
                length = int(attention_mask[i].sum().item())
                prepared.append(self.prepare(input_ids[i:i+1, :length], attention_mask[i:i+1, :length],
                    labels[i:i+1, :length], prefix_token_ids=prefix))
            return {**{key: pad_sequence([row[key][0] for row in prepared], batch_first=True,
                       padding_value=-100 if key == 'labels' else 0)
                       for key in ('inputs_embeds', 'attention_mask', 'position_ids', 'labels')},
                    'use_cache': False}
        if input_ids.ndim != 2 or input_ids.shape != attention_mask.shape:
            raise ValueError('matching batch/sequence tensors required')
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError('label shape mismatch')
        prefix_length = 0 if prefix_token_ids is None else prefix_token_ids.numel()
        if prefix_length and (labels is None or input_ids.shape[0] != 1
                              or prefix_token_ids.ndim != 1):
            raise ValueError('context prefix is training-only with microbatch one')
        block_length = prefix_length + len(self.prompt)
        if input_ids.shape[1] + block_length > self.backbone.config.max_position_embeddings:
            raise ValueError('sequence plus soft prompt exceeds model context')
        if labels is not None and not torch.any(labels[:, 1:] != -100):
            raise ValueError('at least one causal target required')
        if not torch.all((attention_mask == 0) | (attention_mask == 1)):
            raise ValueError('binary attention mask required')
        if not torch.all(attention_mask[:, 0] == 1) or torch.any(attention_mask[:, 1:] > attention_mask[:, :-1]):
            raise ValueError('nonempty right-padded sequences required')
        if labels is not None and torch.any(labels[attention_mask == 0] != -100):
            raise ValueError('padding labels must be ignored')
        embeddings = self.backbone.get_input_embeddings()(input_ids)
        prompt = self.prompt.to(embeddings.dtype)
        if prefix_length:
            prefix = self.backbone.get_input_embeddings()(prefix_token_ids).detach()
            prompt = torch.cat((prefix, prompt), dim=0)
        rows, masks, targets = [], [], []
        for i in range(input_ids.shape[0]):
            offset = int(self.bos_token_id is not None and input_ids[i, 0].item() == self.bos_token_id)
            if self.system_header_ids:
                header = input_ids[i, offset:offset + len(self.system_header_ids)].tolist()
                if header != list(self.system_header_ids):
                    raise ValueError('native system header required for CSPD insertion')
                offset += len(self.system_header_ids)
            rows.append(torch.cat((embeddings[i, :offset], prompt, embeddings[i, offset:]), dim=0))
            masks.append(torch.cat((attention_mask[i, :offset], attention_mask.new_ones(block_length), attention_mask[i, offset:])))
            if labels is not None:
                targets.append(torch.cat((labels[i, :offset], labels.new_full((block_length,), -100), labels[i, offset:])))
        mask = torch.stack(masks)
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        result = {'inputs_embeds': torch.stack(rows), 'attention_mask': mask,
                  'position_ids': positions, 'use_cache': False}
        if targets:
            result['labels'] = torch.stack(targets)
        return result

    def forward(self, input_ids, attention_mask, labels=None, *, prefix_token_ids=None):
        return self.backbone(**self.prepare(input_ids, attention_mask, labels,
                                           prefix_token_ids=prefix_token_ids))

    def save_prompt(self, path, identity):
        # Serialize the small prompt in memory, then use ordinary file writes.
        # Mounted output stores may reject the serializer's native file I/O.
        payload = save({'prompt': self.prompt.detach().cpu().contiguous()},
                       metadata={'identity': identity, 'format': 'trace-soft-prompt-v1'})
        Path(path).write_bytes(payload)

    def load_prompt(self, path, identity):
        from safetensors import safe_open
        with safe_open(str(path), framework='pt', device='cpu') as handle:
            if handle.metadata() != {'identity': identity, 'format': 'trace-soft-prompt-v1'}:
                raise ValueError('prompt identity mismatch')
        state = load_file(str(path))
        if set(state) != {'prompt'} or state['prompt'].shape != self.prompt.shape:
            raise ValueError('prompt shape mismatch')
        if state['prompt'].dtype != torch.float32 or not torch.isfinite(state['prompt']).all():
            raise ValueError('invalid prompt values')
        with torch.no_grad():
            self.prompt.copy_(state['prompt'].to(self.prompt.device))
