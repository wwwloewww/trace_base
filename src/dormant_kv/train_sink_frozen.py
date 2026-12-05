"""Train independent sink-frozen ALFWorld KV modules on pinned train cohorts."""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import distributed as dist

from .baseline import QwenPolicy
from .online_distill import PrefixLogits
from .residual_kv import NEUTRAL_PROMPT, ResidualKVPrefix, neutral_prompt_ids
from .routing import DormantRoute
from .train_lora import cold_start, optimize_updates, save_checkpoint, training_rows


def read_cohort(directory, cohort):
    path = directory / cohort["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != cohort["sha256"]:
        raise ValueError(f"Frozen train cohort checksum mismatch: {path}")
    rows = training_rows(path)
    if len(rows) != cohort["examples"] or any(r["family"] != cohort["family"] for r in rows):
        raise ValueError(f"Invalid frozen cohort: {path}")
    return rows


def train(args, rank, world):
    spec = json.loads(args.spec.read_text())
    if world != spec["world_size"] or spec["mode"] != "no-think" or spec["split"] != "train":
        raise ValueError("Sink-frozen workers use the pinned train-only no-think recipe")
    rows = read_cohort(args.spec.parent, spec["positive_cohort"])
    pools = {cohort["family"]: [r["student_prompt"] for r in read_cohort(args.spec.parent, cohort)]
             for cohort in spec["negative_cohorts"]}
    dormant = spec["lambda_dorm"] > 0 or spec["lambda_wake"] > 0
    if dormant and (len(pools) != 3 or spec["positive_cohort"]["family"] in pools):
        raise ValueError("Routing needs exactly the three other frozen train families")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    torch.set_float32_matmul_precision("highest")
    policy = QwenPolicy(args.model_dir)
    teacher = copy.deepcopy(policy.model).requires_grad_(False).eval()
    tokens = neutral_prompt_ids(policy.tokenizer, 32)
    prefix = ResidualKVPrefix(policy.model, torch.tensor([tokens], device=policy.model.device), freeze_sink=True)
    reference = load_file(args.model_dir / "initial-kv.safetensors")
    with torch.no_grad():
        for key, tensor in (("keys", prefix.initial_keys), ("values", prefix.initial_values)):
            torch.testing.assert_close(tensor.cpu(), reference[key], atol=0, rtol=0)
    policy.prefix = prefix
    route = DormantRoute(policy, prefix, pools.values(), spec["lambda_dorm"], spec["lambda_wake"],
                         spec["tau_wake"]) if dormant else None
    cold_valid = cold_start(policy, rows, False, spec["seed"] + 100_000, rank, world)
    if rank == 0:
        record = {**spec, "teacher": "frozen_bare", "skip_tokens": 0,
                  "cold_start_valid": cold_valid, "cold_start_draws": 24,
                  "prefix_init_text": NEUTRAL_PROMPT, "prefix_init_token_ids": tokens,
                  "prefix_init_shape": list(prefix.initial_keys.shape), "content_parameter_shape":
                      list(prefix.delta_keys_content.shape)}
        (args.output / "training.json").write_text(json.dumps(record, indent=2) + "\n")

    def checkpoint(step, _epoch_end):
        if step == spec["updates"]:
            with torch.no_grad():
                state = prefix.materialize()
                for key, tensor in state.items():
                    torch.testing.assert_close(tensor[:, :, :1].cpu(), reference[key][:, :, :1], atol=0, rtol=0)
                save_checkpoint(state, args.output, "kv-prefix", step)

    optimize_updates(policy, PrefixLogits(prefix), teacher, rows, list(prefix.adapter_state().values()),
                     rank=rank, world=world, seed=spec["seed"], steps_per_epoch=math.ceil(len(rows) / world),
                     total_steps=spec["updates"], warmup=spec["warmup_steps"], peak_lr=spec["lr_values"],
                     min_lr_ratio=spec["min_lr_ratio"], thinking=False, output=args.output, update_teacher=None,
                     checkpoint=checkpoint, key_value_lrs=(spec["lr_keys"], spec["lr_values"]), routing=route)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        train(args, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
