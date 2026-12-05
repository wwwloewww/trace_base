"""Freeze the complete diagnosis task/seed schedule without launching jobs."""
import argparse
import json
from pathlib import Path

from trace_base.cli import load_config
from trace_base.diagnosis_schedule import build_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--schedule-id', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default='configs/pilot.toml')
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
    schedule = build_schedule(config, manifest, args.schedule_id)
    with Path(args.output).open('x') as stream:
        json.dump(schedule, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'status': 'planned_not_executed', 'episodes': schedule['episode_count'],
                      'schedule_hash': schedule['schedule_hash']}))


if __name__ == '__main__':
    main()
