"""Collect LEAFE-style successful rewinds from ALFWorld training games."""

from collections import deque
from dataclasses import dataclass
import argparse
import json
from pathlib import Path
import random
import re

from .alfworld_env import Game, State, list_games
from .baseline import QwenPolicy, make_prompt, run_episode


REFLECTION = re.compile(r"<step>\s*(\d+)\s*</step>\s*<experience>(.+?)</experience>", re.DOTALL)


@dataclass
class Branch:
    prefix: list[tuple[State, str]]
    reflection: str
    depth: int
    parent: int | None = None
    replaced_action: str | None = None


def state_from_record(record: dict) -> State:
    return State(**{**record, "actions": tuple(record["actions"])})


def rewind_options(trajectory, failures, goal, policy, thinking, seed, period, *, sample=False):
    checkpoints = list(range(period, len(trajectory), period)) + [len(trajectory)]
    proposed = set()
    for index, end in enumerate(checkpoints):
        if end < 2:
            continue
        prefix = trajectory[:end]
        history = "\n".join(
            f"Step {i}: {state.observation}\nChosen command: {action}"
            for i, (state, action) in enumerate(prefix, 1)
        )
        status = failures if end == len(trajectory) else "in progress"
        prompt = (
            f"Task: {goal}\nStatus: {status}\n{history}\n"
            f"Choose one earlier decision from step 1 to {end - 1} to retry. "
            "Describe what the observed feedback indicates and what to try differently. "
            "Return <step>number</step><experience>brief advice</experience>."
        )
        text = policy.generate(prompt, thinking, seed + index, rollout_sample=sample)["text"].rsplit("</think>", 1)[-1]
        match = REFLECTION.search(text)
        if match:
            step, experience = int(match[1]), match[2].strip()
            if 1 <= step < end and experience and (step, experience) not in proposed:
                proposed.add((step, experience))
                yield trajectory[: step - 1], experience, trajectory[step - 1][1]


def collect_flips(
    game: Game, policy: QwenPolicy, thinking: bool, seed: int,
    *, max_depth: int = 3, max_branches: int = 100, max_solutions: int = 3, period: int = 10,
    sample_branches: bool = False,
) -> dict:
    if min(max_branches, max_solutions, period) < 1 or max_depth < 0:
        raise ValueError("Invalid rollback-tree bounds")
    branches = deque([Branch([], "", 0)])
    attempts, flips = [], []
    while branches and len(attempts) < max_branches and len(flips) < max_solutions:
        branch = branches.popleft()
        number = len(attempts)
        rollout = run_episode(
            game, policy, thinking, seed + number * 1009, max_steps=50,
            prefix=branch.prefix, reflection=branch.reflection, environment_feedback=True,
            rollout_sample=sample_branches and branch.depth > 0,
        )
        attempts.append({**rollout, "parent": branch.parent, "depth": branch.depth,
                         "replayed_actions": [action for _, action in branch.prefix]})
        if rollout["success"]:
            if not branch.depth:
                break
            corrected = rollout["turns"][0]
            state = state_from_record(corrected["state"])
            bare_prompt = make_prompt(rollout["goal"], state, branch.prefix)
            action = corrected["action"]
            if action == branch.replaced_action or action not in state.actions:
                continue
            flips.append({
                "task_id": game.task_id, "family": game.family, "seed": seed,
                "attempt": number, "parent": branch.parent, "step": len(branch.prefix) + 1,
                "reflection": branch.reflection, "original_action": branch.replaced_action,
                "corrected_action": action, "admissible_actions": list(state.actions),
                "student_prompt": bare_prompt,
                "teacher_prompt": (f"{bare_prompt}\nExperience from the previous attempt:\n{branch.reflection}"
                                   f"\nA successful action at this state was <action>{action}</action>. "
                                   "Use the evidence to produce a response of your own."),
                "corrected_completion": corrected["text"], "terminal_reward": 1,
            })
            continue
        if branch.depth >= max_depth:
            continue
        trajectory = [*branch.prefix, *((state_from_record(turn["state"]), turn["action"])
                                        for turn in rollout["turns"] if turn["action"] is not None)]
        for prefix, reflection, replaced_action in rewind_options(
            trajectory, rollout["termination"], rollout["goal"], policy, thinking,
            seed + number * 1009 + 700, period, sample=sample_branches,
        ):
            branches.append(Branch(prefix, reflection, branch.depth + 1, parent=number,
                                   replaced_action=replaced_action))
    return {"task_id": game.task_id, "seed": seed, "attempts": attempts, "flips": flips}


def collection_cohort(train, families, per_family, seed):
    rng = random.Random(seed)
    return [game for family in sorted(set(families))
            for game in rng.sample([g for g in train if g.family == family], per_family)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--families", nargs="+", choices=("Clean", "Heat", "Cool", "PickTwo"),
                        default=["Clean", "Heat", "Cool", "PickTwo"])
    parser.add_argument("--mode", choices=("think", "no-think"), required=True)
    parser.add_argument("--max-think-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--per-family", type=int, required=True)
    parser.add_argument("--max-branches", type=int, default=100)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--game-ids", nargs="+")
    parser.add_argument("--sample-branches", action="store_true")
    parser.add_argument("--kv-checkpoint", type=Path, help="Mount one static KV module throughout collection")
    args = parser.parse_args()
    if args.per_family < 1 or args.max_think_tokens < 1 or not 0 <= args.shard < args.shards:
        parser.error("Invalid cohort or shard selection")
    train = list_games(args.data_dir, "train")
    if args.game_ids:
        by_id = {game.task_id: game for game in train}
        if len(set(args.game_ids)) != len(args.game_ids) or set(by_id) != set(args.game_ids):
            parser.error("Packaged game IDs do not match the frozen shard")
        cohort = [by_id[task_id] for task_id in args.game_ids]
    else:
        cohort = collection_cohort(train, args.families, args.per_family, args.seed)[args.shard :: args.shards]
    policy = QwenPolicy(args.model_dir, max_think_tokens=args.max_think_tokens,
                        kv_checkpoint=args.kv_checkpoint)
    for game in cohort:
        path = args.output_dir / f"{game.task_id}.json"
        if path.exists():
            continue
        result = collect_flips(game, policy, args.mode == "think", args.seed, max_branches=args.max_branches,
                               sample_branches=args.sample_branches)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".partial")
        temporary.write_text(json.dumps(result, ensure_ascii=False) + "\n")
        temporary.replace(path)
        print({"task_id": game.task_id, "attempts": len(result["attempts"]), "flips": len(result["flips"])},
              flush=True)


if __name__ == "__main__":
    main()
