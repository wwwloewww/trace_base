"""Compose two completed student prompts in the specified left-to-right order."""
import argparse
import json
from pathlib import Path

from trace_base.cli import load_config
from trace_base.prompt_artifact import compose_candidate_prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--module', action='append', required=True, help='Completed training directory, in order')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = compose_candidate_prompts(args.module, args.output, load_config(args.config),
                                      json.loads(Path('manifests/student_weights.json').read_text()))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
