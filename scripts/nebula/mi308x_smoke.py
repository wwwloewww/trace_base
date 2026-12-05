"""MI308X single-device preflight. Uses the image's ROCm torch; installs nothing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
import urllib.error


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def digest_file(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_assets(directory, repo):
    verified = {}
    for manifest in ('student_weights_expected.json', 'student_tokenizer.json'):
        data = json.loads((repo/'manifests'/manifest).read_text())
        for name, expected in data['files'].items():
            checksum = expected['sha256'] if isinstance(expected, dict) else expected
            path = directory/name
            if not path.is_file() or digest_file(path) != checksum:
                raise ValueError('asset_missing_or_hash_mismatch:' + name)
            verified[name] = checksum
    return verified


def probe_api(base_url):
    # No credentials printed or persisted. Key is optional; 401/403 proves only
    # transport reachability, not authentication or model invocation permission.
    headers = {}
    key = os.environ.get('DASHSCOPE_API_KEY')
    if key:
        headers['Authorization'] = 'Bearer ' + key
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(urllib.request.Request(base_url.rstrip('/')+'/models', headers=headers), timeout=30) as response:
            status = response.status
    except urllib.error.HTTPError as exc:
        status = exc.code
    return {'http_status': status, 'credential_supplied': bool(key),
            'transport_reachable': True, 'authenticated_models_read': bool(key and status == 200)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--repo-dir', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--api-base-url', required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {'status':'running','started_at_unix':time.time(),'scope':'synthetic_smoke_no_benchmark'}
    def save():
        (args.output_dir/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    save()
    try:
        # Some platform images require common_io to initialise before torch.
        import importlib.util
        if importlib.util.find_spec('common_io') is not None:
            import common_io  # noqa: F401
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trace_base.soft_prompt import FrozenSoftPrompt
        from trace_base.generation import greedy_decode, parse_student_action
        report['runtime'] = {'torch':torch.__version__, 'hip':torch.version.hip,
                             'transformers':transformers.__version__}
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError('ROCm_GPU_required_do_not_install_CUDA_wheel')
        if torch.cuda.device_count() != 1:
            raise RuntimeError('single_visible_GPU_required')
        device = torch.cuda.get_device_properties(0)
        report['device'] = {'name':device.name,'total_memory_bytes':device.total_memory,
                            'bf16_supported':torch.cuda.is_bf16_supported()}
        if '308' not in device.name or not report['device']['bf16_supported']:
            raise RuntimeError('MI308X_BF16_device_required')
        # Native SDPA math backend avoids CUDA-only extensions and known AMD
        # efficient-attention precision variation during this first preflight.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        report['attention'] = 'sdpa_math'
        report['assets'] = verify_assets(args.model_dir, args.repo_dir)
        report['api'] = probe_api(args.api_base_url)
        if report['api']['http_status'] not in (200,401,403):
            raise RuntimeError('unexpected_API_transport_response')
        save()
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
            trust_remote_code=False, torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda:0')
        model.eval()
        wrapper = FrozenSoftPrompt(model, 256, seed=17,
            special_token_ids=tokenizer.all_special_ids,
            system_header_ids=tokenizer.encode('<|im_start|>system\n', add_special_tokens=False))
        # Synthetic full-thinking target only: this tests gradients, not learning.
        messages = [{'role':'system','content':'You are a concise assistant.'},
                    {'role':'user','content':'What is 2 + 3?'}]
        context = tokenizer.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True, enable_thinking=True)
        target = '<think>Two plus three equals five.</think>\n5.' + tokenizer.eos_token
        context_ids = tokenizer.encode(context, add_special_tokens=False)
        target_ids = tokenizer.encode(target, add_special_tokens=False)
        ids = torch.tensor([context_ids+target_ids], device='cuda:0')
        labels = ids.clone(); labels[:, :len(context_ids)] = -100
        optimizer = torch.optim.AdamW([wrapper.prompt], lr=1e-4)
        before = wrapper.prompt.detach().clone()
        result = wrapper(ids, torch.ones_like(ids), labels)
        loss = result.loss
        if not torch.isfinite(loss): raise RuntimeError('nonfinite_loss')
        loss.backward()
        grad = wrapper.prompt.grad
        if grad is None or not torch.isfinite(grad).all() or grad.norm().item() == 0:
            raise RuntimeError('invalid_prompt_gradient')
        if any(param.grad is not None for param in model.parameters()):
            raise RuntimeError('backbone_must_be_frozen')
        grad_norm = grad.norm().item(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
        report['soft_prompt_step'] = {'loss':loss.item(),'gradient_norm':grad_norm,
            'prompt_changed':not torch.equal(before, wrapper.prompt.detach()),'backbone_frozen':True,
            'target_contains_thinking':True}
        if not report['soft_prompt_step']['prompt_changed']:raise RuntimeError('optimizer_no_change')
        del result, loss, before, ids, labels
        torch.cuda.empty_cache()
        sampled = greedy_decode(wrapper, torch.tensor([context_ids],device='cuda:0'),
            eos_token_ids=[tokenizer.eos_token_id], max_new_tokens=4096, max_length='model',
            use_prompt=False, sampling={'temperature':0.6,'top_p':0.95,'top_k':20}, sampling_seed=101)
        full = tokenizer.decode(sampled['token_ids'], skip_special_tokens=False)
        # Preserve exact generated token IDs and text, never action-only training data.
        (args.output_dir/'thinking_generation.json').write_text(json.dumps({**sampled,'text':full},ensure_ascii=False,indent=2)+'\n')
        if sampled['finish_reason'] != 'stop' or '<think>' not in full or '</think>' not in full:
            raise RuntimeError('thinking_generation_incomplete')
        action = full.split('</think>',1)[1].replace(tokenizer.eos_token,'').strip()
        parsed = parse_student_action(action, call_id_prefix='mi308x-smoke')
        report['generation'] = {'tokens':len(sampled['token_ids']),'finish_reason':sampled['finish_reason'],
                                'thinking_complete':True,'action_valid':bool(parsed)}
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        report['status'] = 'pass'
    except Exception as exc:
        report['status'] = 'fail'; report['error_type'] = type(exc).__name__
        # Avoid arbitrary library errors/URLs that could contain credentials.
        save()
        raise
    finally:
        report['finished_at_unix'] = time.time(); save()


if __name__ == '__main__':
    main()
