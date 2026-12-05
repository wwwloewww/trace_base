"""Restore a bitwise-verified ALFWorld parent cache from an exported child cache."""
import argparse
import hashlib
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file


def tensor_digest(cache):
    digest=hashlib.sha256()
    for key in sorted(cache):
        digest.update(key.encode())
        digest.update(cache[key].contiguous().view(torch.int16).numpy().tobytes())
    return digest.hexdigest()


def restore(checkpoint, rollback):
    with safe_open(rollback,framework='pt') as archive:
        meta=archive.metadata()
        if not meta or hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=meta.get('child_sha256'):
            raise ValueError('The rollback record does not match this exported child cache')
        child=load_file(checkpoint)
        restored={}
        for key,value in child.items():
            original=(value.double()-archive.get_tensor(f'{key}.effective_delta')).to(value.dtype)
            indices=archive.get_tensor(f'{key}.exception_indices')
            original.view(torch.int16).flatten()[indices]=archive.get_tensor(f'{key}.exception_bits')
            restored[key]=original
    if tensor_digest(restored)!=meta['parent_tensor_sha256']:
        raise ValueError('The restored cache did not reproduce the parent bits')
    return restored


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--rollback',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to replace the existing output checkpoint')
    save_file(restore(args.checkpoint,args.rollback),args.output)


if __name__=='__main__':
    main()
