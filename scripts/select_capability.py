"""Summarize completed TRACE labels and explicitly select one teaching target."""
import argparse
import json
from pathlib import Path

from trace_base.analyst import materialize_capability, selection_candidates
from trace_base.cli import load_config
from trace_base.storage import Store, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pilot_16k.toml')
    parser.add_argument('--ledger', default='runs/pilot16k/state.sqlite')
    parser.add_argument('--schedule', default='manifests/diagnosis_16k_analysis_current_v1.json')
    parser.add_argument('--reports', default='runs/pilot16k')
    parser.add_argument('--discovery-id', required=True)
    parser.add_argument('--select', help='Explicit candidate ID; omit to summarize without selecting')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    schedule = json.loads(Path(args.schedule).read_text())
    manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
    records = []
    for row in schedule['episodes']:
        record = json.loads((Path(args.reports) / (row['episode_id'] + '.json')).read_text())['trajectory']
        if any(record[k] != row[v] for k, v in
               [('trajectory_id', 'episode_id'), ('task_id', 'task_id'), ('seed', 'seed')]):
            raise ValueError('trajectory differs from frozen schedule')
        records.append(record)
    store = Store(args.ledger, config, False)
    try:
        candidates = selection_candidates(store, config, schedule, records, args.discovery_id)
        ids = [c['capability_id'] for c in candidates]
        if args.select and args.select not in ids:
            raise ValueError('selection is outside frozen candidates')
        # Require all comparison candidates before making any selection.
        capabilities = [materialize_capability(store, config, manifest, records,
            args.discovery_id, cid, mock=False) for cid in ids]
        selected_stage = None
        if args.select:
            selected = materialize_capability(store, config, manifest, records,
                args.discovery_id, args.select, mock=False, select=True)
            capabilities = [selected if c['capability_id'] == args.select else c for c in capabilities]
            selected_stage = f'labels:{args.discovery_id}:{args.select}:capability:selected'
        result = {'discovery_id': args.discovery_id, 'source_hash': digest(records),
                  'capabilities': capabilities, 'selected_stage': selected_stage}
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists() and json.loads(output.read_text()) != result:
            raise ValueError('use a separate output for a different selection state')
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(result, ensure_ascii=False))
    finally:
        store.db.close()


if __name__ == '__main__':
    main()
