"""ALFWorld online SDFT with a same-base teacher."""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random

import torch
from torch import distributed as dist

from trace_base.lora import FrozenLoRA

from .alfworld_env import parse_action, tagged_action
from .baseline import QwenPolicy
from .online_distill import EMALinear, PrefixLogits, completion_forward_kl


def attach_ema(teacher, student):
    pairs = []
    for name in student.adapted_names:
        projection = student.backbone.get_submodule(name)
        parent, attribute = name.rsplit(".", 1)
        target = EMALinear(projection.base)
        setattr(teacher.get_submodule(parent), attribute, target)
        pairs.append((target, projection))
    return pairs


def sync_gradients(parameters, world, active):
    if world == 1:
        return
    packed = torch.cat([parameter.grad.reshape(-1) for parameter in parameters])
    dist.all_reduce(packed)
    packed.div_(active)
    offset = 0
    for parameter in parameters:
        size = parameter.numel()
        parameter.grad.copy_(packed[offset: offset + size].view_as(parameter))
        offset += size


def training_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    keys = set()
    for row in rows:
        key = (row["task_id"], row["seed"], row["attempt"], row["step"])
        if (key in keys or row["terminal_reward"] != 1
                or row["original_action"] == row["corrected_action"]
                or row["corrected_action"] not in row["admissible_actions"]):
            raise ValueError(f"Invalid or duplicate verified counterfactual: {key}")
        keys.add(key)
    return rows


def anchor_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    keys = set()
    for row in rows:
        key = (row["task_id"], row["prompt_sha256"])
        if (key in keys or row["student_prompt"] != row["teacher_prompt"]
                or row["action"] not in row["admissible_actions"] or row["action"].split()[0] == "go"
                or "family" in row):
            raise ValueError(f"Invalid or duplicate interaction anchor: {key}")
        keys.add(key)
    return rows


def rotating_batches(streams, seed, updates):
    """Keep each configured stream balanced across independent shuffled epochs."""
    if any(width < 1 or count < width for count, width in streams):
        raise ValueError('Each stream must contain enough distinct rows for one batch')
    rng = random.Random(seed)
    decks = [[] for _ in streams]
    for _ in range(updates):
        draws = []
        for deck, (count, width) in zip(decks, streams, strict=True):
            if len(deck) < width:
                held = set(deck)
                fresh = rng.sample(range(count), count)
                deck.extend(i for i in fresh if i not in held)
                deck.extend(i for i in fresh if i in held)
            draws.append(deck[:width])
            del deck[:width]
        yield draws


def balanced_batches(wake_count, dorm_count, seed, updates):
    return rotating_batches(((wake_count, 4), (dorm_count, 4)), seed, updates)


def cold_start(policy, rows, thinking, seed, rank, world):
    local_valid = 0
    for draw in range(rank, 24, world):
        row = rows[draw % len(rows)]
        sample = policy.generate(row["student_prompt"], thinking, seed + draw, training_sample=True)
        legal = parse_action(sample["text"], tuple(row["admissible_actions"])) is not None
        local_valid += legal and (not thinking or "</think>" in sample["text"])
    valid = torch.tensor(local_valid, device="cuda")
    if world > 1:
        dist.all_reduce(valid)
    return int(valid)


def lr_multiplier(step, total_steps, warmup_steps, min_ratio):
    if step <= warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def train(args, rank, world):
    rows = training_rows(args.inputs)
    anchors = anchor_rows(args.anchor_inputs) if args.anchor_inputs else None
    replay = training_rows(args.replay_inputs) if args.replay_inputs else None
    static_prefix = args.carrier == "kv-prefix"
    projected_prefix = args.carrier == "kv-reparam"
    residual_prefix = args.carrier == "kv-residual"
    frozen_teacher_prefix = projected_prefix or residual_prefix
    prefix_run = static_prefix or frozen_teacher_prefix
    if args.family and (not rows or any(row["family"] != args.family for row in rows)):
        raise ValueError("A KV module may only train on its own task family")
    if anchors is not None:
        if (world != 8 or len(anchors) != 182 or any('family' in row for row in rows)
                or (replay is None and len(rows) != 182)
                or (replay is not None and (len(rows) < 2 or len(replay) != 182 or any('family' in row for row in replay)))):
            raise ValueError("Balanced training requires eight ranks and verified unlabeled training pools")
        steps_per_epoch = args.updates if replay is not None else math.ceil(len(rows) / 4)
    else:
        steps_per_epoch = math.ceil(len(rows) / world) if prefix_run or args.include_partial_batch else len(rows) // world
    if not steps_per_epoch:
        raise ValueError("Not enough verified counterfactuals for one distributed update")
    total_steps = args.updates or steps_per_epoch * args.epochs
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()

    policy = QwenPolicy(args.model_dir)
    teacher_base = copy.deepcopy(policy.model).requires_grad_(False).eval()
    update_teacher = None
    initialization = {}
    if frozen_teacher_prefix:
        if residual_prefix:
            from .residual_kv import NEUTRAL_PROMPT, ResidualKVPrefix, neutral_prompt_ids

            if args.base_kv:
                from safetensors.torch import load_file

                base = load_file(args.base_kv, device=str(policy.model.device))
                student = ResidualKVPrefix(policy.model, base_state=base)
                with torch.no_grad():
                    initial = student.materialize()
                    if any(not torch.equal(initial[k].view(torch.int16), base[k].view(torch.int16)) for k in base):
                        raise ValueError('Zero residual did not reproduce the frozen parent cache bitwise')
                initialization = {'parent_kv_sha256': args.base_kv_sha256, 'initial_cache_exact_parent': True,
                                  'prefix_init_shape': list(student.initial_keys.shape)}
            else:
                token_ids = neutral_prompt_ids(policy.tokenizer, args.slots)
                prompt_ids = torch.tensor([token_ids], device=policy.model.device)
                student = ResidualKVPrefix(policy.model, prompt_ids)
                initialization = {"prefix_init_text": NEUTRAL_PROMPT, "prefix_init_token_ids": token_ids,
                                  "prefix_init_shape": list(student.initial_keys.shape)}
        else:
            from .reparameterized_kv import ReparameterizedKVPrefix

            student = ReparameterizedKVPrefix(policy.model, slots=args.slots, seed=args.seed)
        policy.prefix = student
        student_model, teacher = PrefixLogits(student), teacher_base
    elif static_prefix:
        from trace_base.kv_prefix import FrozenKVPrefix

        student = FrozenKVPrefix(policy.model, slots=args.slots, seed=args.seed)
        target = FrozenKVPrefix(teacher_base, slots=args.slots, seed=args.seed).requires_grad_(False)
        policy.prefix = student
        student_model, teacher = PrefixLogits(student), PrefixLogits(target)

        @torch.no_grad()
        def update_teacher():
            for name, weight in target.adapter_state().items():
                weight.lerp_(student.adapter_state()[name], 0.01)
    else:
        student = FrozenLoRA(policy.model, rank=16, alpha=32, seed=args.seed)
        student_model, teacher = student.backbone, teacher_base
        if anchors is None:
            ema_pairs = attach_ema(teacher, student)

            def update_teacher():
                for target, source in ema_pairs:
                    target.update(source.lora_a, source.lora_b, source.scale)
    parameters = list(student.adapter_state().values())
    warmup = args.warmup_steps if args.warmup_steps is not None else max(1, math.ceil(total_steps * 0.1))
    if warmup > total_steps or any(not 1 <= checkpoint <= total_steps for checkpoint in args.save_steps):
        raise ValueError("Warmup and checkpoint steps must fit within the update budget")
    thinking = args.mode == "think"
    skip_tokens = 3 if thinking else 0
    cold_valid = None if anchors is not None else cold_start(policy, rows, thinking, args.seed + 100_000, rank, world)
    if rank == 0:
        configuration = {"rank": 16, "ema_alpha": 0.01, "loss": "forward_kl", "skip_tokens": skip_tokens,
                         "cold_start_valid": cold_valid, "cold_start_draws": 24, "world_size": world,
                         "learning_rate": args.learning_rate, "epochs": args.epochs, "seed": args.seed,
                         "mode": args.mode, "examples": len(rows), "updates": total_steps}
        if prefix_run:
            configuration.pop("rank")
            configuration.update(carrier=args.carrier, family=args.family, slots=args.slots,
                                 lambda_dorm=0, layers=policy.model.config.num_hidden_layers,
                                 epochs=math.ceil(total_steps / steps_per_epoch))
        if frozen_teacher_prefix:
            configuration.update(ema_alpha=0.0, teacher="frozen_bare",
                                 warmup_steps=warmup, min_lr_ratio=args.min_lr_ratio,
                                 checkpoint_steps=sorted(set(args.save_steps) | {total_steps}),
                                 input_sha256=args.input_sha256)
        if residual_prefix:
            configuration.update(initialization, trainable_parameters=sum(p.numel() for p in parameters))
        if args.record_draws:
            configuration.update(carrier=args.carrier, teacher="frozen_bare" if frozen_teacher_prefix else "ema",
                                 warmup_steps=warmup, min_lr_ratio=args.min_lr_ratio,
                                 steps_per_epoch=steps_per_epoch, gradient_clip=1.0,
                                 checkpoint_steps=sorted(set(args.save_steps) | {total_steps}),
                                 input_sha256=args.input_sha256,
                                 trainable_parameters=sum(p.numel() for p in parameters))
            if not prefix_run:
                configuration.update(alpha=32)
        if anchors is not None:
            configuration.update(teacher="frozen_bare", ema_alpha=0.0, cold_start_draws=0,
                                 anchor_examples=len(anchors), anchor_sha256=args.anchor_sha256,
                                 wake_ranks=[0, 1, 2, 3], dorm_ranks=[4, 5, 6, 7])
        if replay is not None:
            configuration.update(replay_examples=len(replay), replay_sha256=args.replay_sha256,
                                 round2_ranks=[0, 1], replay_ranks=[2, 3])
        if thinking:
            configuration["short_completion_skip_tokens"] = 0
        (args.output / "training.json").write_text(json.dumps(configuration, indent=2) + "\n")
    if cold_valid == 0 and not residual_prefix:
        raise RuntimeError("Cold-start sample produced no admissible actions in 24 concurrent draws")

    def checkpoint(step, epoch_end):
        if frozen_teacher_prefix:
            if step in args.save_steps or step == total_steps:
                with torch.no_grad():
                    save_checkpoint(student.materialize(), args.output, "kv-prefix", step)
                    if args.base_kv:
                        save_checkpoint(student.adapter_state(), args.output, "residual-delta", step)
        elif args.carrier == "lora" and args.save_steps:
            if step in args.save_steps or step == total_steps:
                save_checkpoint(student.adapter_state(), args.output, "lora", step)
        elif epoch_end and (not static_prefix or step == total_steps):
            name = "kv-prefix" if static_prefix else "lora"
            save_checkpoint(student.adapter_state(), args.output, name, step)

    optimize_updates(policy, student_model, teacher, rows, parameters, rank=rank, world=world,
                     seed=args.seed, steps_per_epoch=steps_per_epoch, total_steps=total_steps,
                     warmup=warmup, peak_lr=args.learning_rate, min_lr_ratio=args.min_lr_ratio,
                     thinking=thinking, output=args.output, update_teacher=update_teacher,
                     checkpoint=checkpoint, record_draws=args.record_draws, anchors=anchors, replay=replay)


def optimize_updates(policy, student_model, teacher, rows, parameters, *, rank, world, seed,
                     steps_per_epoch, total_steps, warmup, peak_lr, min_lr_ratio, thinking,
                     output, update_teacher, checkpoint, key_value_lrs=None, routing=None, record_draws=False,
                     anchors=None, replay=None):
    groups = [{"params": [p], "lr": lr} for p, lr in zip(parameters, key_value_lrs, strict=True)
              ] if key_value_lrs is not None else [{"params": parameters, "lr": peak_lr}]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    peak_rates = [g["lr"] for g in groups]
    rng = random.Random(seed)
    batches = balanced_batches(len(rows), len(anchors), seed, total_steps) if anchors is not None else None
    dorm_rank = anchors is not None and rank >= 4
    replay_rank = replay is not None and 2 <= rank < 4
    if replay is not None:
        batches = rotating_batches(((len(rows), 2), (len(replay), 2), (len(anchors), 4)), seed, total_steps)
    step = 0
    skip_tokens = 3 if thinking else 0
    while step < total_steps:
        if batches is None:
            order = rng.sample(range(len(rows)), len(rows))
        for group in range(steps_per_epoch):
            if step == total_steps:
                break
            if replay is not None:
                recent, old, dorm = next(batches)
                row_index = dorm[rank - 4] if dorm_rank else old[rank - 2] if replay_rank else recent[rank]
                active = world
            elif batches is not None:
                wake, dorm = next(batches)
                row_index = dorm[rank - 4] if dorm_rank else wake[rank]
                active = world
            else:
                active = min(world, len(order) - group * world)
                if rank < active:
                    row_index = order[group * world + rank]
            step += 1
            optimizer.zero_grad(set_to_none=True)
            sample_seed = seed + step * world + rank
            device = parameters[0].device
            action, completion = None, None
            if rank < active:
                row = (anchors if dorm_rank else replay if replay_rank else rows)[row_index]
                sample = policy.generate(row["student_prompt"], thinking, sample_seed, training_sample=True)
                completion = torch.tensor(sample["token_ids"], device=device, dtype=torch.long)
                action = parse_action(sample["text"], tuple(row["admissible_actions"]))
                if thinking and "</think>" not in sample["text"]:
                    action = None
                if record_draws:
                    draw = {"step": step, "row_index": row_index, "seed": sample_seed,
                            "admissible": action is not None, "action": action or tagged_action(sample["text"]),
                            "tokens": int(completion.numel())}
                    if anchors is not None:
                        draw['stream'] = 'dorm' if dorm_rank else 'wake'
                    if replay is not None and not dorm_rank:
                        draw['source'] = 'replay' if replay_rank else 'round2'
                    with (output / f"draws-rank-{rank:02d}.jsonl").open("a") as log:
                        log.write(json.dumps(draw) + "\n")
            scored_tokens = 0
            if completion is None or completion.numel() == 0:
                loss = sum(parameter.view(-1)[0] * 0.0 for parameter in parameters)
            else:
                # Keep the think mask when possible, but score short completions in full.
                effective_skip = skip_tokens if completion.numel() > skip_tokens else 0
                scored_tokens = completion.numel() - effective_skip
                loss = completion_forward_kl(
                    student_model, teacher,
                    policy.encode(row["student_prompt"], thinking).input_ids[0],
                    policy.encode(row["teacher_prompt"], thinking).input_ids[0],
                    completion,
                    skip_tokens=effective_skip,
                )
            sdft = loss.detach()
            alpha_pos = alpha_neg = 0.0
            if routing is not None and rank < active:
                route_loss, alpha_pos, alpha_neg = routing(row["student_prompt"], sample_seed)
                loss = loss + route_loss
            stats = torch.tensor(
                [float(loss.detach()), int(action is not None), int(not torch.isfinite(loss)), scored_tokens,
                 int(completion is not None and completion.numel() == 0),
                 int(completion is not None and 0 < completion.numel() <= 3),
                 float(sdft), float(alpha_pos), float(alpha_neg)], device=device)
            if anchors is not None:
                half = stats.new_zeros(4)
                offset = 2 if dorm_rank else 0
                half[offset] = stats[6]
                half[offset + 1] = stats[1]
                stats = torch.cat((stats, half))
            if world > 1:
                dist.all_reduce(stats)
            if stats[2]:
                raise FloatingPointError("Nonfinite forward KL")
            loss.backward()
            sync_gradients(parameters, world, active)
            norms = [torch.nn.utils.clip_grad_norm_(g["params"], 1.0, error_if_nonfinite=True)
                     for g in optimizer.param_groups]
            multiplier = lr_multiplier(step, total_steps, warmup, min_lr_ratio)
            for param_group, peak_rate in zip(optimizer.param_groups, peak_rates, strict=True):
                param_group["lr"] = peak_rate * multiplier
            optimizer.step()
            if update_teacher is not None:
                update_teacher()
            if rank == 0:
                metric = {"step": step, "loss": float(stats[0] / active), "valid": int(stats[1]),
                          "samples": active, "gradient_norm": float(torch.stack(norms).norm()),
                          "lr": optimizer.param_groups[0]["lr"],
                          "scored_tokens": int(stats[3]), "empty_completions": int(stats[4]),
                          "short_completions": int(stats[5])}
                if key_value_lrs is not None:
                    metric.update(sdft_kl=float(stats[6] / active), key_grad_norm=float(norms[0]),
                                  val_grad_norm=float(norms[1]), delta_key_l2=float(parameters[0].detach().norm()),
                                  lr_keys=optimizer.param_groups[0]["lr"], lr_values=optimizer.param_groups[1]["lr"])
                if routing is not None:
                    metric.update(alpha_pos=float(stats[7] / active), alpha_neg_mean=float(stats[8] / active))
                if anchors is not None:
                    metric.update(loss_wake=float(stats[9] / 4), valid_wake=int(stats[10]), samples_wake=4,
                                  loss_dorm=float(stats[11] / 4), valid_dorm=int(stats[12]), samples_dorm=4)
                with (output / "steps.jsonl").open("a") as log:
                    log.write(json.dumps(metric) + "\n")
                print(metric, flush=True)
                checkpoint(step, group + 1 == steps_per_epoch or step == total_steps)


def save_checkpoint(state, output, name, step):
    from safetensors.torch import save_file

    save_file({key: weight.detach().cpu().contiguous() for key, weight in state.items()},
              output / f"{name}-step-{step:06d}.safetensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("think", "no-think"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--carrier", choices=("lora", "kv-prefix", "kv-reparam", "kv-residual"), default="lora")
    parser.add_argument("--family", choices=("Clean", "Heat", "Cool", "PickTwo"))
    parser.add_argument("--slots", type=int, default=16)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--min-lr-ratio", type=float, default=0.0)
    parser.add_argument("--save-steps", type=int, nargs="+", default=())
    parser.add_argument("--input-sha256")
    parser.add_argument("--include-partial-batch", action="store_true")
    parser.add_argument("--record-draws", action="store_true")
    parser.add_argument("--anchor-inputs", type=Path)
    parser.add_argument("--anchor-sha256")
    parser.add_argument("--replay-inputs", type=Path)
    parser.add_argument("--replay-sha256")
    parser.add_argument("--base-kv", type=Path)
    parser.add_argument("--base-kv-sha256")
    args = parser.parse_args()
    if args.epochs < 1 or args.learning_rate <= 0:
        parser.error("Expected a positive training budget and learning rate")
    if args.carrier == "kv-prefix" and (not args.family or args.slots < 1 or not args.updates or args.updates < 1):
        parser.error("KV prefix training requires a family, slots and an explicit update budget")
    if args.carrier in ("kv-reparam", "kv-residual") and (
            args.slots < 1 or not args.updates or args.updates < 1):
        parser.error("KV training requires slots and an explicit update budget")
    if args.family and args.carrier not in ("kv-prefix", "kv-residual"):
        parser.error("Single-family training requires a static or residual KV carrier")
    if args.carrier == "kv-residual" and (args.slots != 32 or not args.input_sha256):
        parser.error("Residual KV training requires 32 neutral prompt tokens and a frozen cohort SHA-256")
    if (args.warmup_steps is not None and args.warmup_steps < 0) or not 0 <= args.min_lr_ratio <= 1:
        parser.error("Invalid warmup or minimum learning-rate ratio")
    if args.input_sha256:
        if hashlib.sha256(args.inputs.read_bytes()).hexdigest() != args.input_sha256:
            parser.error("Training cohort SHA-256 mismatch")
    if args.anchor_inputs or args.anchor_sha256:
        if not (args.anchor_inputs and args.anchor_sha256 and args.input_sha256 and args.record_draws
                and args.mode == 'no-think' and args.carrier in ('kv-residual', 'lora') and not args.family):
            parser.error("Matched anchor training requires pinned no-think mixed pools and recorded draws")
        if hashlib.sha256(args.anchor_inputs.read_bytes()).hexdigest() != args.anchor_sha256:
            parser.error("Anchor pool SHA-256 mismatch")
    if any((args.replay_inputs, args.replay_sha256, args.base_kv, args.base_kv_sha256)):
        if not (args.replay_inputs and args.replay_sha256 and args.base_kv and args.base_kv_sha256
                and args.anchor_inputs and args.carrier == 'kv-residual' and args.updates):
            parser.error('Parent KV training requires pinned parent, replay, anchor, and update budget')
        for path, expected in ((args.replay_inputs, args.replay_sha256), (args.base_kv, args.base_kv_sha256)):
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                parser.error(f'SHA-256 mismatch for {path.name}')
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if world > 1:
        dist.init_process_group("nccl")
    try:
        train(args, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
