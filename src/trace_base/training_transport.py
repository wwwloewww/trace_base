"""Download a minimal admitted training export without teacher API records."""
import hashlib
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import unquote, urlsplit

from .artifacts import sha256_file
from .storage import digest


FILES = {'training.sqlite', 'episodes.json', 'overfit-episodes.json', 'inputs.json'}


def describe_training_export(directory, config, *, allow_diagnostic=False):
    root = Path(directory)
    metadata = json.loads((root / 'inputs.json').read_text())
    admission = json.loads((root / 'admission.json').read_text())
    diagnostic = metadata.get('diagnostic_only', False)
    if diagnostic:
        if (not allow_diagnostic or len(admission.get('accepted', [])) != 4
                or admission.get('rejected') or admission['length_admission']['protocol_revision_required']
                or admission['assistant_samples'] <= 0):
            raise ValueError('four individually admitted episodes are for overfit only')
    if ((admission['status'] != 'ready' and not diagnostic) or metadata['config_hash'] != digest(config)
            or metadata['dataset_hash'] != admission['dataset_hash']):
        raise ValueError('admitted export matching this configuration required')
    ledger = root / 'training.sqlite'
    with closing(sqlite3.connect(ledger.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        identity = db.execute('SELECT fingerprint FROM identity WHERE id=1').fetchone()
        if identity != (digest({'config': config, 'mock': False, 'storage_protocol': 2}),):
            raise ValueError('training ledger identity mismatch')
        if db.execute('SELECT COUNT(*) FROM reservations').fetchone()[0]:
            raise ValueError('upload only the minimal training export')
        names = {row[0] for row in db.execute('SELECT name FROM stages')}
        required = {metadata['package_stage'], metadata['behavior_stage'],
                    'teacher-batch:' + metadata['batch_id']}
        row = db.execute('SELECT payload FROM stages WHERE name=?', (metadata['behavior_stage'],)).fetchone()
        behavior = json.loads(row[0]) if row else {}
        source = behavior.get('criteria_source_stage')
        if source:
            original_row = db.execute('SELECT payload FROM stages WHERE name=?', (source,)).fetchone()
            original = json.loads(original_row[0]) if original_row else {}
            if (not original or original.get('criteria_source_stage')
                    or original.get('checks') != behavior.get('checks')
                    or original.get('capability_id') != behavior.get('capability_id')):
                raise ValueError('training export changed original behavior criteria')
            required.add(source)
        if admission.get('admission_exception'):
            required.add('training-admission-exception:' + admission['package_hash'])
        episodes = json.loads((root / 'episodes.json').read_text())
        overfit = json.loads((root / 'overfit-episodes.json').read_text())
        if (not episodes or len(set(episodes)) != len(episodes) or len(set(overfit)) != 4
                or len(overfit) != 4 or not set(overfit) <= set(episodes)):
            raise ValueError('complete production and four-episode diagnostic schedules required')
        required.update('episode:' + eid + suffix for eid in episodes for suffix in (':started', ':result'))
        if not required <= names or any(not n.startswith('behavior-judgment:') for n in names - required):
            raise ValueError('training export has missing evidence or unrelated stages')
        if db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal':
            # A live WAL must never be omitted from a database upload.
            wal = Path(str(ledger) + '-wal')
            if wal.exists() and wal.stat().st_size:
                raise ValueError('close and checkpoint the training export before upload')
    files = {name: {'size': (root / name).stat().st_size,
                    'sha256': sha256_file(root / name)} for name in sorted(FILES)}
    return {'input_id': digest(files), 'files': files}


def download_training_inputs(descriptor, directory, opener):
    identity = descriptor['input_id']
    files = descriptor['files']
    if not re.fullmatch(r'[0-9a-f]{64}', identity) or set(files) != FILES:
        raise ValueError('complete training export and input identity required')
    for name, row in files.items():
        parsed = urlsplit(row['url'])
        expected = f'/visual-intelligence/example-namespace/trace-base/training-inputs/{identity}/{name}'
        maximum = 256 * 1024 * 1024 if name == 'training.sqlite' else 1024 * 1024
        if (parsed.scheme != 'https'
                or parsed.netloc != 'trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com'
                or unquote(parsed.path) != expected or parsed.fragment
                or type(row['size']) is not int or not 0 < row['size'] <= maximum
                or not re.fullmatch(r'[0-9a-f]{64}', row['sha256'])):
            raise ValueError('invalid training input object')
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    for name, row in files.items():
        sha, size = hashlib.sha256(), 0
        pending = root / (name + '.pending')
        try:
            with opener.open(row['url'], timeout=60) as response, pending.open('xb') as handle:
                for block in iter(lambda: response.read(65536), b''):
                    size += len(block)
                    if size > row['size']:
                        raise ValueError('training input exceeds expected size')
                    sha.update(block)
                    handle.write(block)
            if size != row['size'] or sha.hexdigest() != row['sha256']:
                raise ValueError('training input integrity mismatch')
            pending.replace(root / name)
        finally:
            pending.unlink(missing_ok=True)
    return json.loads((root / 'inputs.json').read_text())
