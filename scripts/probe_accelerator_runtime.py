"""Measure actual device memory and BF16 operators without downloading model weights."""
import argparse
import json
from pathlib import Path
import time
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model-weights')
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result = {'scope': 'runtime_operators_only_not_8b_model_capacity',
              'python_executable': sys.executable,
              'hardware_capacity_passed': False, 'research_result': False}
    try:
        import torch
        result.update(torch_version=torch.__version__, cuda_version=torch.version.cuda,
                      cuda_available=torch.cuda.is_available())
        if not result['cuda_available']:
            raise RuntimeError('current project environment has no usable CUDA backend')
        props = torch.cuda.get_device_properties(0)
        result.update(device_name=props.name, total_memory_bytes=props.total_memory,
                      compute_capability=list(torch.cuda.get_device_capability(0)),
                      bf16_native=torch.cuda.is_bf16_supported(including_emulation=False),
                      device_count=torch.cuda.device_count())
        torch.manual_seed(17)
        x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16)
        y = x @ x.T
        q = torch.randn(1, 2, 32, 64, device='cuda', dtype=torch.bfloat16)
        z = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        torch.cuda.synchronize()
        result.update(bf16_matmul_finite=bool(torch.isfinite(y).all()),
                      bf16_sdpa_finite=bool(torch.isfinite(z).all()),
                      free_memory_bytes=torch.cuda.mem_get_info()[0])
        result['hardware_capacity_passed'] = result['bf16_matmul_finite'] and result['bf16_sdpa_finite']
        if args.model_weights:
            result['hardware_capacity_passed'] = False
            from trace_base.cli import load_config
            from trace_base.student_assets import load_student
            from trace_base.inference_smoke import check_inference_capacity
            import transformers
            result['transformers_version'] = transformers.__version__
            config = load_config('configs/qwen-kimi-kimi-cspd-mb4-highest-v1.toml')
            model, tokenizer, _ = load_student(config, args.model_weights)
            tokens = tokenizer.encode('<|im_start|>system\nCheck the order before changing its status. ', add_special_tokens=False)
            capacity = check_inference_capacity(model, tokens, max_length=40960, max_new_tokens=16)
            result['model_inference'] = capacity
            result['hardware_capacity_passed'] = capacity['inference_capacity_passed']
            result['scope'] = 'frozen_8b_native_context_synthetic_decode_not_benchmark_validation'
    except Exception as exc:
        result.update(hardware_capacity_passed=False, error_type=type(exc).__name__, error=str(exc))
    result['wall_seconds'] = time.monotonic() - started
    (root / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return 0 if result['hardware_capacity_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
