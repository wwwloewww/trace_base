"""Download only pinned public tokenizer/config assets, never model weights."""
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
FILES = ['tokenizer.json', 'tokenizer_config.json', 'config.json',
         'generation_config.json', 'vocab.json', 'merges.txt']


def main():
    root = Path(snapshot_download('Qwen/Qwen3-8B', revision=REVISION, allow_patterns=FILES,
                local_dir='work/student/Qwen3-8B', max_workers=2, token=False))
    config = json.loads((root / 'tokenizer_config.json').read_text())
    manifest = {'model_id': 'Qwen/Qwen3-8B', 'revision': REVISION,
                'scope': 'tokenizer_and_configuration_only_no_weights',
                'files': {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in FILES},
                'chat_template_sha256': hashlib.sha256(config['chat_template'].encode()).hexdigest()}
    output = Path('manifests/student_tokenizer.json')
    output.write_text(json.dumps(manifest, indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    main()
