"""Run paired Qwen3-8B decoding modes in the local ALFWorld text environment."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
from time import monotonic

from .alfworld_env import Episode, Game, State, list_games, parse_action, tagged_action


def make_prompt(goal: str, state: State, history: list[tuple[State, str]]) -> str:
    recent = "\n".join(
        f"Observation: {previous.observation}\nAction: {action}"
        for previous, action in history[-5:]
    )
    commands = "\n".join(state.actions)
    return (
        f"Complete the household task: {goal}\n"
        f"Recent steps:\n{recent}\nCurrent observation:\n{state.observation}\n"
        f"Available commands:\n{commands}\n"
        "Choose exactly one available command and return it inside <action> and </action> tags."
    )


class QwenPolicy:
    def __init__(self, model_dir: Path, lora_checkpoint: Path | None = None, *, max_think_tokens: int = 512,
                 kv_checkpoint: Path | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_think_tokens = max_think_tokens
        self.prefix = None
        if lora_checkpoint and kv_checkpoint:
            raise ValueError("Evaluate a single carrier at a time")
        if not torch.cuda.is_available() or not torch.version.hip:
            raise RuntimeError("The baseline worker requires a ROCm GPU")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        ).to("cuda").eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        if lora_checkpoint is not None:
            from safetensors.torch import load_file
            from trace_base.lora import FrozenLoRA

            adapter = FrozenLoRA(self.model, rank=16, alpha=32)
            saved = load_file(lora_checkpoint)
            parameters = adapter.adapter_state()
            if saved.keys() != parameters.keys():
                raise ValueError("Checkpoint does not match Qwen3-8B rank-16 LoRA parameters")
            with torch.no_grad():
                for name, parameter in parameters.items():
                    if parameter.shape != saved[name].shape:
                        raise ValueError(f"Unexpected LoRA parameter shape: {name}")
                    parameter.copy_(saved[name])
        if kv_checkpoint is not None:
            from safetensors.torch import load_file
            from trace_base.kv_prefix import FrozenKVPrefix

            saved = load_file(kv_checkpoint)
            if set(saved) != {"keys", "values"} or saved["keys"].ndim != 4:
                raise ValueError("Invalid KV prefix checkpoint")
            self.prefix = FrozenKVPrefix(self.model, slots=saved["keys"].shape[2])
            with torch.no_grad():
                for name, parameter in self.prefix.adapter_state().items():
                    if parameter.shape != saved[name].shape:
                        raise ValueError(f"Unexpected KV prefix parameter shape: {name}")
                    parameter.copy_(saved[name])

    def encode(self, prompt: str, thinking: bool):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=thinking,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")

    def prepare_turn(self, ids):
        if self.prefix is None:
            return ids, {}
        prepared = self.prefix.prepare_generation(ids.input_ids, ids.attention_mask)
        offset = self.prefix.generation_prefix_length
        prepared["cache_position"] = self.torch.arange(
            offset, offset + ids.input_ids.shape[1], device=ids.input_ids.device)
        return prepared, {}

    def generate(self, prompt: str, thinking: bool, seed: int, *, training_sample: bool = False,
                 rollout_sample: bool = False) -> dict:
        torch = self.torch
        ids = self.encode(prompt, thinking)
        decoding = (
            {"max_new_tokens": self.max_think_tokens, "do_sample": True, "temperature": 0.6,
             "top_p": 0.95, "top_k": 20}
            if thinking else {"max_new_tokens": 96, "do_sample": False}
        )
        if training_sample:
            decoding = {"max_new_tokens": 1024, "do_sample": True, "temperature": 1.0,
                        "top_p": 1.0, "top_k": 0}
        elif rollout_sample and not thinking:
            decoding = {"max_new_tokens": 96, "do_sample": True, "temperature": 0.7,
                        "top_p": 0.95, "top_k": 0}
        start = monotonic()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.inference_mode():
            torch.manual_seed(seed)
            prepared, metadata = self.prepare_turn(ids)
            output = self.model.generate(**prepared, **decoding)
        generated = output[0, ids.input_ids.shape[-1]:].tolist()
        text = self.tokenizer.decode(generated, skip_special_tokens=False)
        return {
            "text": text,
            "token_ids": generated,
            "token_count": len(generated),
            "truncated": len(generated) == decoding["max_new_tokens"],
            "seconds": monotonic() - start,
            **metadata,
        }


def run_episode(
    game: Game, policy: QwenPolicy, thinking: bool, seed: int, max_steps: int,
    *, prefix: list[tuple[State, str]] | None = None, reflection: str | None = None,
    environment_feedback: bool = False, rollout_sample: bool = False,
) -> dict:
    episode = Episode(game, max_steps)
    start = monotonic()
    history = list(prefix or [])
    turns = []
    try:
        if history:
            state = episode.replay(history)
            initial = history[0][0]
        else:
            state = initial = episode.reset()
        goal = initial.observation.rsplit("Your task is to:", 1)[-1].strip()
        reason = "step_limit"
        for index in range(len(history), max_steps):
            prompt = make_prompt(goal, state, history)
            if reflection and index == len(prefix or []):
                prompt += f"\nExperience from the previous attempt:\n{reflection}"
            generation = policy.generate(prompt, thinking, seed + index, rollout_sample=rollout_sample)
            text = generation["text"]
            if thinking and "</think>" not in text:
                action = None
            else:
                action = tagged_action(text) if environment_feedback else parse_action(text, state.actions)
            turns.append({"state": asdict(state), "prompt": prompt, "action": action,
                          "admissible": action in state.actions, **generation})
            if action is None:
                reason = "invalid_action"
                break
            history.append((state, action))
            state = episode.step(action)
            if state.done or state.won:
                reason = "won" if state.won else "environment_done"
                break
        return {
            "task_id": game.task_id,
            "family": game.family,
            "goal": goal,
            "thinking": thinking,
            "seed": seed,
            "success": state.won,
            "terminal_state": asdict(state),
            "termination": reason,
            "turns": turns,
            "seconds": monotonic() - start,
        }
    finally:
        episode.close()


def select_pilot(games: list[Game], per_family: int, seed: int) -> list[Game]:
    if not per_family:
        return games
    rng = random.Random(seed)
    selected = []
    for family in sorted({game.family for game in games}):
        family_games = [game for game in games if game.family == family]
        selected.extend(rng.sample(family_games, min(per_family, len(family_games))))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-family", type=int, default=2, help="0 uses the complete split")
    parser.add_argument("--modes", nargs="+", choices=("no-think", "think"), default=["no-think", "think"])
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--families", nargs="+", choices=("Clean", "Cool", "Examine", "Heat", "PickPlace", "PickTwo"))
    parser.add_argument("--lora-checkpoint", type=Path)
    parser.add_argument("--kv-checkpoint", type=Path)
    parser.add_argument("--fusion-checkpoint", type=Path)
    parser.add_argument("--environment-feedback", action="store_true")
    parser.add_argument("--max-think-tokens", type=int, default=512)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.per_family < 0 or args.max_think_tokens < 1 or not 0 <= args.shard < args.shards:
        parser.error("Invalid pilot or shard selection")

    cohort = list_games(args.data_dir, "valid_seen")
    if args.families:
        cohort = [game for game in cohort if game.family in args.families]
    games = select_pilot(cohort, args.per_family, args.seed)
    games = games[args.shard :: args.shards]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.fusion_checkpoint:
        if args.kv_checkpoint or args.lora_checkpoint or args.modes != ["no-think"]:
            parser.error("Fusion uses one no-think carrier")
        from .trigger_fusion import FusionPolicy

        policy = FusionPolicy(args.model_dir, args.fusion_checkpoint)
    else:
        policy = QwenPolicy(args.model_dir, args.lora_checkpoint, max_think_tokens=args.max_think_tokens,
                            kv_checkpoint=args.kv_checkpoint)
    for game in games:
        for mode in args.modes:
            path = args.output_dir / mode / f"{game.task_id}.json"
            if path.exists():
                continue
            result = run_episode(game, policy, mode == "think", args.seed, max_steps=50,
                                 environment_feedback=args.environment_feedback)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".partial")
            temporary.write_text(json.dumps(result, ensure_ascii=False) + "\n")
            temporary.replace(path)
            print({key: result[key] for key in ("task_id", "thinking", "success", "termination", "seconds")}, flush=True)


if __name__ == "__main__":
    main()
