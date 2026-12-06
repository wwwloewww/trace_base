"""Frozen Qwen3/Llama/Qwen2 backbones with explicit LoRA adapters."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class LowRankLinear(nn.Module):
    def __init__(self, base, *, rank, alpha, generator):
        super().__init__()
        self.base = base
        base.requires_grad_(False)
        self.scale = alpha/rank
        shape = (rank,base.in_features)
        a = torch.empty(shape).uniform_(-1/math.sqrt(base.in_features),1/math.sqrt(base.in_features),generator=generator)
        self.lora_a = nn.Parameter(a.to(base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device))

    def forward(self, x):
        update = F.linear(F.linear(x,self.lora_a.to(x.dtype)),self.lora_b.to(x.dtype))
        return self.base(x)+update*self.scale


class FrozenLoRA(nn.Module):
    carrier_type = 'lora'
    generation_prefix_length = 0
    targets = ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')

    def __init__(self, backbone, rank=16, alpha=32, *, seed=17):
        super().__init__()
        if backbone.config.model_type not in {'qwen3', 'llama', 'qwen2'} or rank < 1 or alpha <= 0:
            raise ValueError('valid Qwen3, Llama or Qwen2 LoRA configuration required')
        self.backbone = backbone
        backbone.requires_grad_(False)
        self.checkpoint_training = False
        generator = torch.Generator().manual_seed(seed)
        self.adapted_names = []
        for name,module in list(backbone.named_modules()):
            if name.rsplit('.',1)[-1] in self.targets:
                if not isinstance(module,nn.Linear):
                    raise ValueError('target projection already wrapped')
                parent_name,attribute = name.rsplit('.',1)
                parent = backbone.get_submodule(parent_name)
                setattr(parent,attribute,LowRankLinear(module,rank=rank,alpha=alpha,generator=generator))
                self.adapted_names.append(name)
        if len(self.adapted_names) != 7*backbone.config.num_hidden_layers:
            raise ValueError('incomplete q/k/v/o/MLP adapter coverage')
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if self.checkpoint_training:
            from transformers.modeling_layers import GradientCheckpointingLayer
            for layer in self.backbone.modules():
                if isinstance(layer,GradientCheckpointingLayer):
                    layer.training = mode
        return self

    def enable_gradient_checkpointing(self):
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.checkpoint_training = True
        self.train(self.training)

    def adapter_state(self):
        return {name:p for name,p in self.named_parameters() if name.endswith(('lora_a','lora_b'))}

    def prepare_generation(self,input_ids,attention_mask):
        return {'input_ids':input_ids,'attention_mask':attention_mask,
                'position_ids':(attention_mask.long().cumsum(-1)-1).clamp_min(0),'use_cache':True}

    def hidden_states(self,input_ids,attention_mask):
        positions = (attention_mask.long().cumsum(-1)-1).clamp_min(0)
        return self.backbone.model(input_ids=input_ids,attention_mask=attention_mask,
            position_ids=positions,use_cache=False).last_hidden_state

    def forward(self,input_ids,attention_mask):
        return self.backbone.lm_head(self.hidden_states(input_ids,attention_mask))
