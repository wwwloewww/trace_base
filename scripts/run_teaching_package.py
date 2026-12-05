"""Generate a real A package from a selected capability and visible training requests."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from trace_base.cli import load_config
from trace_base.price_lock import load_prices
from trace_base.providers import Bailian
from trace_base.records import Capability
from trace_base.retail import Retail
from trace_base.storage import Store, digest
from trace_base.teaching import generate_package, branch_teacher_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/pilot_16k_kimi.toml')
    p.add_argument('--ledger', default='runs/kimi-v1/state.sqlite')
    p.add_argument('--reports', default='runs/pilot16k')
    p.add_argument('--schedule', default='manifests/diagnosis_16k_analysis_kimi_v1.json')
    p.add_argument('--checkout', default='work/upstream/tau2-bench')
    p.add_argument('--prices', default='manifests/api_unpriced_authorization_kimi.json')
    p.add_argument('--capability-stage', required=True)
    p.add_argument('--package-id', required=True)
    p.add_argument('--request-timeout', type=int, default=None)
    p.add_argument('--parent-stage')
    p.add_argument('--repair-revision', action='store_true', help='At most two model repairs of frozen-field drift; never relax validation')
    p.add_argument('--feedback', help='JSON list of bounded training/validation feedback')
    p.add_argument('--output', required=True)
    p.add_argument('--task-cards', help='Frozen simulator opening-request cards for explicit same-task protocol')
    p.add_argument('--task-card-stage', help='Reuse frozen visible training request cards from this ledger')
    args = p.parse_args()
    if Path(args.output).exists():
        raise ValueError('new output path required')
    if args.request_timeout is not None and not 1 <= args.request_timeout <= 3600:
        raise ValueError('request timeout must be between 1 and 3600 seconds')
    config = load_config(args.config)
    store = Store(args.ledger, config, False)
    try:
        # Keep the running diagnosis ledger's original fingerprint. Freeze the
        # user-authorized A-model policy separately for all package revisions.
        config = branch_teacher_config(config)
        store.save_stage('teaching:model-policy:v1', {
            key: value for key, value in config['api'].items()
            if key.startswith('teacher_')})
        capability = Capability.model_validate(store.stage(args.capability_stage)).model_dump()
        selected = store.stage('capability-selection:' + capability['discovery_version'])
        if (not selected or selected['capability_id'] != capability['capability_id']
                or capability['mock'] or capability['selection_status'] != 'selected'):
            raise ValueError('completed capability selection required before teaching')
        adapter = Retail(args.checkout, config['benchmark']['manifest'])
        if args.task_cards and args.task_card_stage:
            raise ValueError('choose only one frozen task-card source')
        if args.task_card_stage:
            bundle = store.stage(args.task_card_stage)
            if (not bundle or bundle.get('scope') !=
                    'observed_initial_user_requests_and_native_tool_names_not_hidden_task_scenarios'):
                raise ValueError('frozen visible training request cards required')
            cards = bundle['cards']
            ids = [r['task_id'] for r in cards]
            if (not cards or len(ids) != len(set(ids))
                    or not set(ids).issubset(set(adapter.manifest['splits']['train_demo']))
                    or any(set(r) != {'task_id', 'description', 'tools'} for r in cards)):
                raise ValueError('frozen cards must contain unique training tasks only')
            store.save_stage('teaching-task-cards:' + args.package_id, bundle)
        elif args.task_cards:
            bundle = json.loads(Path(args.task_cards).read_text())
            if (adapter.manifest.get('data_protocol') != 'same_task_full_retail_v1'
                    or bundle.get('scope') != 'simulator_opening_requests_only_not_hidden_answers_or_student_diagnosis'
                    or bundle.get('manifest_hash') != adapter.manifest['manifest_hash']
                    or bundle.get('hash') != digest({k: v for k, v in bundle.items() if k != 'hash'})):
                raise ValueError('task-card protocol or identity mismatch')
            cards = bundle['cards']
            if (len(cards) != 114 or {r['task_id'] for r in cards} != set(adapter.manifest['splits']['train_demo'])
                    or any(set(r) != {'task_id', 'description', 'tools'} for r in cards)):
                raise ValueError('complete visible task cards required')
            store.save_stage('teaching-task-cards:' + args.package_id, bundle)
        else:
            schedule = json.loads(Path(args.schedule).read_text())
            by_task = {}
            for row in sorted(schedule['episodes'], key=lambda r: (int(r['task_id']), r['seed'])):
                by_task.setdefault(row['task_id'], row)
            cards = []
            sources = {}
            for task in adapter.manifest['splits']['train_demo']:
                # The authorized current analysis excludes pending trajectories.
                # Offer A only observed requests; B retains its full fixed schedule.
                if task not in by_task:
                    continue
                row = by_task[task]
                report = json.loads((Path(args.reports)/(row['episode_id']+'.json')).read_text())
                trajectory = report['trajectory']
                if (trajectory['mock'] or trajectory['task_id'] != task
                        or trajectory['trajectory_id'] != row['episode_id']
                        or trajectory['seed'] != row['seed']
                        or trajectory['split'] != 'train_diagnose'
                        or trajectory['producer_role'] != 'student'
                        or trajectory['producer_identity'].get('max_context') != config['student']['max_context']):
                    raise ValueError('task card source differs from current student diagnosis')
                first_request = next((m.get('content') for m in trajectory['messages']
                                      if m['role']=='user' and m.get('content')), None)
                if not isinstance(first_request, str):
                    raise ValueError('visible initial user request required for task matching')
                adapter.reset(task, 101, split='train_demo')
                tools = [t['function']['name'] for t in adapter.visible_context()['tools']]
                cards.append({'task_id':task,'description':first_request,'tools':tools})
                sources[task] = row['episode_id']
            store.save_stage('teaching-task-cards:' + args.package_id, {
                'scope':'observed_initial_user_requests_and_native_tool_names_not_hidden_task_scenarios',
                'cards':cards, 'source_episodes':sources,
                'unobserved_task_ids': sorted(set(adapter.manifest['splits']['train_demo']) - set(by_task))})
        prices = load_prices(args.prices, config, ('teacher_a',))
        key = os.environ.get(config['api']['api_key_env'])
        if not key:
            credential = subprocess.run(['/usr/bin/security','find-generic-password',
                '-s','agentrsi.idea_1.bailian','-a','zhanghangrui','-w'],capture_output=True,text=True)
            if credential.returncode:
                raise ValueError('Bailian credential unavailable')
            key = credential.stdout.strip()
        provider = Bailian(config['api']['base_url'],key,config['api']['teacher_a'],prices['teacher_a'],
            store,'diagnosis',timeout=args.request_timeout or (1800 if config['api'].get('teacher_enable_thinking') else config['api']['timeout_seconds']),
            max_retries=config['api']['max_retries'],
            default_input_token_limit=None if config['api'].get('teacher_unlimited_input', False) else 64000,
            enable_thinking=config['api'].get('teacher_enable_thinking', False),
            reasoning_effort=config['api'].get('teacher_reasoning_effort'),
            model_output_limit=config['api'].get('teacher_model_output_limit'))
        parent = store.stage(args.parent_stage) if args.parent_stage else None
        if args.parent_stage and parent is None:
            raise ValueError('existing parent package required')
        feedback = json.loads(Path(args.feedback).read_text()) if args.feedback else None
        package = generate_package(provider,store,config,adapter.manifest,capability,cards,
            package_id=args.package_id,parent=parent,feedback=feedback,repair_revision=args.repair_revision)
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        with Path(args.output).open('x') as output:
            json.dump(package,output,ensure_ascii=False,indent=2)
        print(json.dumps({'package_id':package['package_id'],'version':package['version'],
                          'matched_tasks':len(package['matched_task_ids'])}))
    finally:
        store.db.close()


if __name__ == '__main__':
    main()
