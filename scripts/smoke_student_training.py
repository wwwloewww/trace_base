"""Run only inside a separately budgeted/watchdog-bounded CUDA smoke job."""
import argparse
import json
from pathlib import Path
import sys
import time

from trace_base.capacity_smoke import check_training_capacity, cuda_runtime_snapshot
from trace_base.cli import load_config
from trace_base.storage import digest
from trace_base.student_assets import load_student


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('training', 'inference'), default='training')
    parser.add_argument('--config', default='configs/pilot.toml')
    parser.add_argument('--weights', default='work/student/Qwen3-8B')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {'status': 'failed', 'research_result': False}
    def persist_progress(fields):
        report.update(fields)
        temporary = output / 'report.json.pending'
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(output / 'report.json')
    try:
        config = load_config(args.config)
        report['runtime'] = cuda_runtime_snapshot()
        # Persist device identity before loading the 8B model so load failure
        # or watchdog termination still leaves the observed hardware evidence.
        initial_report = output / 'report.json.pending'
        initial_report.write_text(json.dumps(report, indent=2) + '\n')
        initial_report.replace(output / 'report.json')
        model, tokenizer, weights = load_student(config, args.weights, seed=17)
        identity = digest({'config': config, 'weights': weights, 'kind': 'capacity-smoke-v1'})
        tokens = tokenizer.encode('Check the order before changing its status. ', add_special_tokens=False)
        if args.mode == 'training':
            report.update(check_training_capacity(model, tokens, config, output,
                          identity=identity, report_progress=persist_progress))
        else:
            from trace_base.inference_smoke import check_inference_capacity
            report.update(check_inference_capacity(model, tokens,
                          max_length=config['soft_prompt']['max_sequence_length'],
                          report_progress=persist_progress))
        report.update(identity=identity, mode=args.mode,
                      status='passed' if report[args.mode + '_capacity_passed'] else 'insufficient_headroom')
    except Exception as exc:
        report.update(error_type=type(exc).__name__, error=str(exc))
    report['wall_seconds'] = time.monotonic() - started
    temporary = output / 'report.json.pending'
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(output / 'report.json')
    print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
