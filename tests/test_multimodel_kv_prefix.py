"""Offline FP32 invariants for all three supported causal-decoder families."""
import copy
from functools import lru_cache
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast,
                          Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM)

from dormant_kv.generation import (generate_with_cache, generation_inputs,
    inference_checkpointing_disabled, prepare_generation_inputs, policy_generation_inputs)
from dormant_kv.residual_kv import ResidualKVPrefix, neutral_prompt_ids, _DOMAIN_TEXT
from trace_base.kv_prefix import FrozenKVPrefix
from trace_base.lora import FrozenLoRA

FAMILIES = ('qwen3', 'llama', 'qwen2')


def make_model(family, *, dtype=torch.float32):
    torch.manual_seed(19)
    config_class, model_class = {
        'qwen3': (Qwen3Config, Qwen3ForCausalLM),
        'llama': (LlamaConfig, LlamaForCausalLM),
        'qwen2': (Qwen2Config, Qwen2ForCausalLM),
    }[family]
    options = dict(vocab_size=1024, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, attention_dropout=0., pad_token_id=0,
        eos_token_id=None, bos_token_id=1)
    if family == 'qwen3':
        options['head_dim'] = 8
    elif family == 'llama':
        options['rope_scaling'] = {'rope_type': 'llama3', 'factor': 8.,
            'low_freq_factor': 1., 'high_freq_factor': 4., 'original_max_position_embeddings': 32}
    return model_class(config_class(**options)).to(dtype).eval()


@lru_cache(maxsize=2)
def chat_tokenizer(family):
    """A real offline byte-BPE tokenizer with each family's chat controls."""
    special = (['<|begin_of_text|>', '<|start_header_id|>', '<|end_header_id|>', '<|eot_id|>']
               if family == 'llama' else ['<|im_start|>', '<|im_end|>'])
    backend = Tokenizer(models.BPE(unk_token='[UNK]'))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    corpus = ['user\n\n', ' Use available actions. Follow the instructions. Observe carefully. '
              'Proceed carefully. Proceed. Ready. Proceed OK']
    corpus += [body for values in _DOMAIN_TEXT.values() for body in values]
    backend.train_from_iterator(corpus * 4, trainers.BpeTrainer(vocab_size=512,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=['[UNK]', '[PAD]', *special],
        show_progress=False))
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]',
        pad_token='[PAD]', additional_special_tokens=special)


@pytest.mark.parametrize('family', FAMILIES)
def test_zero_residual_matches_native_cache_and_assembled_forward(family):
    tokenizer = chat_tokenizer('llama' if family == 'llama' else 'qwen')
    prefix_ids = torch.tensor([neutral_prompt_ids(tokenizer, 32, 'webshop', model_type=family)])
    backbone = make_model(family);bare = copy.deepcopy(backbone)
    if family == 'llama':
        assert not hasattr(backbone.config, 'layer_types')
        assert not hasattr(backbone.model.layers[0].self_attn, 'q_norm')
        assert not hasattr(backbone.model.layers[0].self_attn, 'k_norm')
    adapter = ResidualKVPrefix(backbone, prefix_ids)
    query = torch.tensor([[11, 12, 13, 14]])
    with torch.no_grad():
        cache = bare.model(input_ids=prefix_ids, use_cache=True).past_key_values
        for i, layer in enumerate(cache.layers):
            assert torch.equal(adapter.initial_keys[i], layer.keys[0])
            assert torch.equal(adapter.initial_values[i], layer.values[0])
        actual = adapter(query, torch.ones_like(query))
        expected = bare(torch.cat((prefix_ids, query), dim=1)).logits[:, -query.shape[1]:]
    error = (actual - expected).abs().max().item()
    assert error < 1e-5, f'{family} max logit error={error}'
    assert adapter.slots == 32
    assert all(p.dtype == torch.float32 and not p.count_nonzero() for p in adapter.adapter_state().values())


@pytest.mark.parametrize('family', FAMILIES)
def test_checkpointed_residual_backward_only_trains_delta(family):
    adapter = ResidualKVPrefix(make_model(family), torch.tensor([[2, 3, 4, 5, 6]]))
    adapter.enable_gradient_checkpointing()
    ids = torch.tensor([[11, 12, 13, 14]])
    adapter(ids, torch.ones_like(ids)).square().mean().backward()
    assert all(p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all()
               and p.grad.abs().sum() > 0 for p in adapter.adapter_state().values())
    assert all(not p.requires_grad and p.grad is None for p in adapter.backbone.parameters())
    assert not adapter.initial_keys.requires_grad and adapter.initial_keys.grad is None
    assert not adapter.initial_values.requires_grad and adapter.initial_values.grad is None


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('slots', [5, 17, 32])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_round2_parent_plus_delta_rolls_back_bitwise(family, slots, dtype):
    m1 = ResidualKVPrefix(make_model(family, dtype=dtype), torch.tensor([list(range(2, 2+slots))]))
    ids = torch.tensor([[41, 42, 43, 44]])
    optimizer = torch.optim.AdamW(m1.adapter_state().values(), lr=.02)
    m1(ids, torch.ones_like(ids)).float().square().mean().backward();optimizer.step()
    parent = {k: v.detach().clone() for k, v in m1.materialize().items()}
    m2 = ResidualKVPrefix(make_model(family, dtype=dtype), base_state=parent)
    assert m2.slots == slots
    optimizer = torch.optim.AdamW(m2.adapter_state().values(), lr=.02)
    m2(ids, torch.ones_like(ids)).float().square().mean().backward();optimizer.step()
    assert any(p.count_nonzero() for p in m2.adapter_state().values())
    for key, value in m2.materialize().items():
        torch.testing.assert_close(value, (parent[key] + m2.adapter_state()['delta_'+key]).to(dtype), atol=0, rtol=0)
    # Rollback retains M1 and clears delta; it does not subtract a rounded cache.
    with torch.no_grad():
        for p in m2.adapter_state().values():p.zero_()
    bit_type = torch.int32 if dtype == torch.float32 else torch.int16
    exception_elements = sum(int(torch.count_nonzero(m2.materialize()[k].view(bit_type) != v.view(bit_type)))
                             for k, v in parent.items())
    assert exception_elements == 0, f'{family}: exception_elements={exception_elements}'
    assert all(p.grad is None for p in m2.backbone.parameters())


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('carrier', ['kv', 'lora'])
@pytest.mark.parametrize('left_padded', [False, True])
def test_six_token_greedy_matches_complete_prefix_at_every_step(family, carrier, left_padded):
    base = make_model(family);bare = copy.deepcopy(base)
    prefix_ids = torch.tensor([[2, 3, 4, 5, 6]])
    adapter = ResidualKVPrefix(base, prefix_ids) if carrier == 'kv' else FrozenLoRA(base, rank=2, alpha=4)
    if carrier == 'lora':
        with torch.no_grad():
            for name, p in adapter.adapter_state().items():
                if name.endswith('lora_b'):p.normal_(std=.01)
    adapter.enable_gradient_checkpointing()
    states = [(m, m.gradient_checkpointing) for m in base.modules() if hasattr(m, 'gradient_checkpointing')]
    query = torch.tensor([[11, 12, 13, 14], [0, 0, 15, 16]]) if left_padded else torch.tensor([[11, 12, 13, 14]])
    mask = query.ne(0).long()
    # Intentionally exercise raw adapter inputs with explicit position_ids.
    prepared = adapter.prepare_generation(query, mask)
    generated = generate_with_cache(base, **prepared, do_sample=False, max_new_tokens=6,
                                    return_dict_in_generate=True, output_scores=True)
    assert len(generated.scores) == 6 and generated.sequences.shape[1] == query.shape[1]+6
    assert all(m.gradient_checkpointing == value for m, value in states)
    with torch.no_grad(), inference_checkpointing_disabled(base):
        for step, score in enumerate(generated.scores):
            full = generated.sequences[:, :query.shape[1]+step]
            full_mask = torch.cat((mask, mask.new_ones((len(query), step))), dim=1)
            if carrier == 'kv':
                full = torch.cat((prefix_ids.expand(len(query), -1), full), dim=1)
                full_mask = torch.cat((mask.new_ones((len(query), adapter.slots)), full_mask), dim=1)
            positions = (full_mask.cumsum(-1)-1).clamp_min(0)
            reference = bare if carrier == 'kv' else base
            expected = reference(full, attention_mask=full_mask, position_ids=positions, use_cache=False).logits[:, -1]
            error = (score - expected).abs().max().item()
            assert error < 1e-5, f'{family}/{carrier} step={step} error={error}'
            assert torch.equal(expected.argmax(-1), generated.sequences[:, query.shape[1]+step])
    # Returning from generation must leave checkpointed training usable.
    base.zero_grad(set_to_none=True)
    adapter(query, mask).square().mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in adapter.adapter_state().values())


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_zero_residual_preserves_signed_zero_without_losing_gradients(family, dtype):
    parent = {k: torch.zeros(2, 2, 5, 8, dtype=dtype) for k in ('keys', 'values')}
    for value in parent.values():value[..., ::2] = -0.
    adapter = ResidualKVPrefix(make_model(family, dtype=dtype), base_state=parent)
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    state = adapter.materialize()
    exception_elements = sum(int(torch.count_nonzero(state[k].view(bits) != v.view(bits))) for k, v in parent.items())
    assert exception_elements == 0
    sum(v.float().sum() for v in state.values()).backward()
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in adapter.adapter_state().values())


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('domain', ['alfworld', 'webshop', 'bfcl', 'scienceworld'])
@pytest.mark.parametrize('slots', [16, 32, 48])
def test_neutral_chat_is_complete_exact_budget_and_domain_aware(family, domain, slots):
    tokenizer = chat_tokenizer('llama' if family == 'llama' else 'qwen')
    ids = neutral_prompt_ids(tokenizer, slots, domain, model_type=family)
    assert len(ids) == slots
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if family == 'llama':
        assert text.startswith('<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n')
        assert text.endswith('<|eot_id|>')
        start = '<|begin_of_text|>'
    else:
        assert text.startswith('<|im_start|>user\n') and text.endswith('<|im_end|>\n')
        start = '<|im_start|>'
    assert ids[0] == tokenizer.convert_tokens_to_ids(start)
    assert tokenizer.unk_token_id not in ids
    assert {'alfworld': 'household', 'webshop': 'shop', 'bfcl': 'tool', 'scienceworld': 'science'}[domain] in text.lower()
    assert ids == neutral_prompt_ids(tokenizer, slots, domain) # Automatic family detection.


def test_neutral_chat_rejects_incomplete_or_unknown_inputs():
    tokenizer = chat_tokenizer('qwen')
    for options in ({'slots': 1}, {'slots': 0}, {'domain': 'unknown'}, {'model_type': 'llama'}, {'model_type': 'mistral'}):
        with pytest.raises(ValueError):neutral_prompt_ids(tokenizer, **options)


def test_generation_flags_and_legacy_metadata_restore_on_exception():
    adapter = FrozenLoRA(make_model('llama'), rank=2, alpha=4);adapter.enable_gradient_checkpointing()
    model = adapter.backbone
    before = [(m, m.gradient_checkpointing) for m in model.modules() if hasattr(m, 'gradient_checkpointing')]
    assert any(value for _, value in before)
    def fail(**kwargs):
        assert not any(m.gradient_checkpointing for m, _ in before)
        raise RuntimeError('expected generation failure')
    model.generate = fail
    with pytest.raises(RuntimeError, match='expected generation failure'):
        generate_with_cache(model, input_ids=torch.tensor([[2, 3]]))
    assert all(m.gradient_checkpointing == value for m, value in before)
    ids = torch.tensor([[2, 3]])
    original = adapter.prepare_generation(ids, torch.ones_like(ids))
    policy = SimpleNamespace(prepare_turn=lambda _: (original, {'legacy': 'preserved'}))
    prepared = generation_inputs(policy, SimpleNamespace(input_ids=ids))
    assert 'position_ids' not in prepared and 'position_ids' in original
    assert policy_generation_inputs(policy, SimpleNamespace(input_ids=ids))[1] == {'legacy': 'preserved'}
    assert torch.equal(prepare_generation_inputs(ids)['input_ids'], ids)


@pytest.mark.parametrize('family', FAMILIES)
def test_parent_shape_validation_and_family_guards(family):
    base = make_model(family)
    # Exercise config-level head_dim fallback even when a version defines it.
    if hasattr(base.config, 'head_dim'):del base.config.head_dim
    state = {k: torch.randn(2, 2, 7, 8) for k in ('keys', 'values')}
    assert ResidualKVPrefix(base, base_state=state).slots == 7
    for invalid in ({'keys': state['keys']}, {k: torch.randn(2, 2, 0, 8) for k in state},
                    {'keys': state['keys'], 'values': torch.randn(2, 2, 6, 8)}):
        with pytest.raises(ValueError):ResidualKVPrefix(make_model(family), base_state=invalid)
    with pytest.raises(ValueError):FrozenKVPrefix(make_model(family), slots=0)
    unsupported = make_model(family);unsupported.config.model_type = 'unknown'
    with pytest.raises(ValueError):FrozenKVPrefix(unsupported, slots=3)
    with pytest.raises(ValueError):FrozenLoRA(unsupported)
