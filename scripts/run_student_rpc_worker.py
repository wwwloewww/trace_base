"""CUDA student generation only; scoped mailbox URLs, no Bailian credential required."""
import argparse
import hashlib
import json
from pathlib import Path

from trace_base.capacity_smoke import cuda_runtime_snapshot
from trace_base.cli import load_config
from trace_base.storage import digest
from trace_base.student_actor import StudentActor
from trace_base.student_protocol import inference_options
from trace_base.student_assets import load_student
from trace_base.student_mailbox import SignedStudentMailbox, readiness_mailbox
from trace_base.student_rpc import serve_requests
from trace_base.providers import ProviderError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--config', default='configs/pilot.toml')
    parser.add_argument('--mailbox', required=True, help='Private scoped-URL file outside archived output')
    parser.add_argument('--output', required=True)
    parser.add_argument('--weights', default='work/student/Qwen3-8B')
    parser.add_argument('--ready-url-file', required=True)
    parser.add_argument('--prompt', help='Completed candidate prompt for evaluation')
    parser.add_argument('--training-report', help='Matching training-report.json')
    parser.add_argument('--d5-adapter', nargs=2, action='append', metavar=('PATH','IDENTITY'),
                        help='D5 adapter.safetensors and expected training identity; repeat to compose')
    parser.add_argument('--persistent', action='store_true', help='Up to 240 isolated episodes in one model session')
    args = parser.parse_args()
    if bool(args.prompt) != bool(args.training_report):
        raise ValueError('prompt and training report must be supplied together')
    if args.d5_adapter and args.prompt:
        raise ValueError('choose D5 adapters or legacy prompt artifact')
    output = Path(args.output).resolve()
    if any(Path(p).resolve().is_relative_to(output) for p in (args.mailbox, args.ready_url_file)):
        raise ValueError('mailbox capabilities must be outside output archive')
    mailbox = SignedStudentMailbox(args.run_id, json.loads(Path(args.mailbox).read_text()), worker=True,
                                   reusable=args.persistent)
    if len(mailbox.urls['request_get']) != (1 if args.persistent else 41):
        raise ValueError('40 generation slots plus one stop slot required')
    output.mkdir(parents=True, exist_ok=False)
    report = {'scope': 'student_generation_worker_not_episode_score', 'status': 'failed', 'requests': []}
    def persist():
        pending = output / 'report.json.pending'
        pending.write_text(json.dumps(report, indent=2) + '\n')
        pending.replace(output / 'report.json')
    def progress(row):
        report['requests'].append(row)
        persist()
    try:
        report['runtime'] = cuda_runtime_snapshot()
        persist()
        config = load_config(args.config)
        model, tokenizer, weights = load_student(config, args.weights, seed=17)
        module_ids = ()
        if args.prompt:
            from trace_base.prompt_artifact import load_candidate_prompt
            artifact_id = load_candidate_prompt(model, args.prompt, args.training_report, config, weights)
            module_ids = (artifact_id,)
            report['prompt_scope'] = 'candidate_evaluation_not_module_registration'
        if args.d5_adapter:
            if config.get('diagnostic',{}).get('stage') != 'D5' or config.get('diagnostic',{}).get('local_user_thinking'):
                raise ValueError('D5 carriers require the D5 protocol with separate cloud simulator')
            from trace_base.adapter_artifacts import load_d5_adapters
            model = load_d5_adapters(model.backbone,tokenizer,args.d5_adapter)
            components = [{'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                           'training_identity':identity} for path,identity in args.d5_adapter]
            descriptor = {'format':'d5-candidate-v1','carrier':getattr(model,'carrier_type','soft_prompt'),
                          'components':components}
            module_ids = (digest(descriptor),)
            report['d5_candidate'] = descriptor
            report['prompt_scope'] = 'd5_candidate_evaluation_not_module_registration'
        student = StudentActor(model, tokenizer, model_id=config['student']['model_id'],
            revision=config['student']['revision'], weight_manifest_hash=digest(weights),
            module_ids=module_ids, use_prompt=bool(module_ids), mock=False,
            max_context=config['student'].get('max_context', 8192), **inference_options(config))
        if config.get('diagnostic', {}).get('local_user_thinking'):
            from trace_base.local_user import RoleSeparatedActor
            user = StudentActor(model, tokenizer, model_id=config['student']['model_id'],
                revision=config['student']['revision'], weight_manifest_hash=digest(weights),
                use_prompt=False, mock=False, max_context=config['student'].get('max_context', 8192),
                enable_thinking=True, max_new_tokens=config['diagnostic'].get('local_user_max_new_tokens', 2048))
            student = RoleSeparatedActor(student, user)
        report.update(status='ready', student_identity=student.identity)
        persist()
        readiness_mailbox(args.run_id, Path(args.ready_url_file).read_text().strip(), worker=True).publish(
            0, {'protocol': 2, 'run_id': args.run_id, 'status': 'ready',
                'student_identity': student.identity}, 30)
        report.update(serve_requests(student, mailbox, run_id=args.run_id, progress=progress,
            max_requests=9600 if args.persistent else 40, seconds=86400 if args.persistent else 2400))
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__)
        if isinstance(exc, ProviderError) and str(exc) in {
            'student_worker_idle_or_total_timeout', 'student_worker_generation_limit',
            'student_worker_total_timeout', 'student_worker_missing_stop',
            'student_mailbox_put_failed', 'student_mailbox_put_unconfirmed',
            'student_mailbox_read_failed', 'student_mailbox_read_invalid_or_unavailable',
            'student_mailbox_payload_too_large',
        }:
            report['error_code'] = str(exc)
    finally:
        try:
            import torch
            report['cuda_peak_memory'] = {
                'scope': 'pytorch_allocator_whole_worker_not_total_device_usage',
                'devices': [{'index': i,
                             'peak_allocated_bytes': torch.cuda.max_memory_allocated(i),
                             'peak_reserved_bytes': torch.cuda.max_memory_reserved(i)}
                            for i in range(torch.cuda.device_count())]}
        except Exception as exc:
            # Optional telemetry must not change the episode or worker outcome.
            report['cuda_peak_memory_error'] = type(exc).__name__
        persist()
    print(json.dumps({'status': report['status'], 'processed_requests': len(report['requests'])}))
    return 0 if report['status'] == 'stopped' else 1


if __name__ == '__main__':
    raise SystemExit(main())
