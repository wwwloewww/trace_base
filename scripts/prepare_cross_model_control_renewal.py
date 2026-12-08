"""Prepare seven-day scoped capabilities; never print their contents."""
import json, sys, time, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'scripts'))
from cross_model_control import RUN, PREFIX, asset, mailboxes
from prepare_webshop_job import bucket


def main():
    private = RUN / 'private/control-renewal-v2'; private.mkdir(parents=True, exist_ok=True, mode=0o700)
    receipt = private / 'prepared.json'
    if receipt.exists():
        print(json.dumps({'already_prepared': True, 'metadata': str(receipt.relative_to(ROOT))})); return
    b = bucket(); boxes = {}; controls = {}
    for slot in range(1, 6):
        name = f'slot{slot:02d}'; prefix = PREFIX + 'control-v2/' + name + '/'
        controls[name] = {'slot': slot, 'request_get': b.sign_url('GET', prefix + 'request/current.json', 604800),
            'status_put': b.sign_url('PUT', prefix + 'status.json', 604800, headers={'Content-Type': 'application/json'})}
        boxes[name] = {'request_object': prefix + 'request/current.json', 'status_object': 'oss://PROJECT_BUCKET/' + prefix + 'status.json'}
    bundle = private / 'control-renewal-v2.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / 'scripts/cross_model_resident_executor.py', 'cross_model_resident_executor.py')
        for name, value in controls.items(): archive.writestr(name + '.json', json.dumps(value))
    bundle.chmod(0o600)
    metadata = {'prepared_at': time.time(), 'validity_seconds': 604800, 'bundle': asset(bundle, bundle.name),
                'mailboxes': boxes, 'previous_mailboxes': mailboxes(), 'automatic_activation': False,
                'legacy_processes_stopped': False}
    receipt.write_text(json.dumps(metadata, indent=2) + '\n'); receipt.chmod(0o600)
    print(json.dumps({'prepared': True, 'metadata': str(receipt.relative_to(ROOT)), 'full_readback_verified': metadata['bundle']['full_readback_verified']}))


if __name__ == '__main__':
    main()
