"""Sequential four-family online SDFT on one shared rank-16 LoRA adapter."""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from torch import distributed as dist

from trace_base.lora import FrozenLoRA

from .baseline import QwenPolicy
from .train_lora import attach_ema, optimize_updates, save_checkpoint, training_rows


FAMILIES = ("Clean", "Heat", "Cool", "PickTwo")


def track_teacher(pairs, alpha):
    for target, source in pairs:
        target.update(source.lora_a, source.lora_b, source.scale, alpha=alpha)


def train(model_dir, spec_path, output, rank, world):
    spec = json.loads(spec_path.read_text())
    stages = spec["stages"]
    if tuple(stage["family"] for stage in stages) != FAMILIES or world != spec["world_size"]:
        raise ValueError("Unexpected stage order or distributed world size")
    choices = []
    for stage in stages:
        source = spec_path.parent / stage["file"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != stage["sha256"]:
            raise ValueError(f"Stage input cohort checksum mismatch: {source}")
        rows = training_rows(source)
        if len(rows) != stage["examples"] or any(row["family"] != stage["family"] for row in rows):
            raise ValueError(f"Invalid stage training cohort: {source}")
        choices.append(rows)

    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        (output / "training.json").write_text(json.dumps(spec, indent=2) + "\n")
    if world > 1:
        dist.barrier()
    policy = QwenPolicy(model_dir)
    teacher = copy.deepcopy(policy.model).requires_grad_(False).eval()
    student = FrozenLoRA(policy.model, rank=spec["rank"], alpha=spec["alpha"], seed=spec["seed"])
    parameters = list(student.adapter_state().values())
    ema_pairs = attach_ema(teacher, student)
    budget = spec["updates_per_stage"]
    for number, (stage, rows) in enumerate(zip(stages, choices, strict=True), 1):
        out = output / f"stage-{number:02d}"
        if rank == 0:
            out.mkdir()
            (out / "cohort.json").write_text(json.dumps(stage, indent=2) + "\n")
            print({"stage": number, "family": stage["family"], "teacher_reset": True}, flush=True)
        # The same student adapter is carried over. Starting with beta=0 replaces all old EMA state.
        track_teacher(ema_pairs, 1.0)

        def checkpoint(step, _epoch_end):
            if step == budget:
                save_checkpoint(student.adapter_state(), out, "lora", step)

        optimize_updates(policy, student.backbone, teacher, rows, parameters, rank=rank, world=world,
                         seed=spec["seed"], steps_per_epoch=math.ceil(len(rows) / world), total_steps=budget,
                         warmup=spec["warmup_steps"], peak_lr=spec["learning_rate"],
                         min_lr_ratio=spec["min_lr_ratio"], thinking=False, output=out,
                         update_teacher=lambda: track_teacher(ema_pairs, spec["ema_alpha"]), checkpoint=checkpoint)
        if world > 1:
            dist.barrier()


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
        train(args.model_dir, args.spec, args.output, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
