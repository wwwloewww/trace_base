"""TextWorld game selection, observations, and deterministic action replay."""

from dataclasses import dataclass
import json
from pathlib import Path
import re


TASK_FAMILIES = {
    "pick_and_place_simple": "PickPlace",
    "look_at_obj_in_light": "Examine",
    "pick_clean_then_place_in_recep": "Clean",
    "pick_heat_then_place_in_recep": "Heat",
    "pick_cool_then_place_in_recep": "Cool",
    "pick_two_obj_and_place": "PickTwo",
}
ACTION = re.compile(r"<action>\s*([^<>\r\n]+?)\s*</action>", re.IGNORECASE)


@dataclass(frozen=True)
class Game:
    task_id: str
    family: str
    path: Path


@dataclass(frozen=True)
class State:
    observation: str
    actions: tuple[str, ...]
    won: bool = False
    done: bool = False
    reward: float = 0.0


def list_games(root: Path, split: str) -> list[Game]:
    if split not in {"train", "valid_seen"}:
        raise ValueError("Gate 1 only uses train and valid_seen")
    split_root = root / split
    games = []
    for path in sorted(split_root.glob("*/*/game.tw-pddl")):
        family = TASK_FAMILIES.get(path.parents[1].name.split("-", 1)[0])
        if family and "Sliced" not in path.parents[1].name and json.loads(path.read_text()).get("solvable") is True:
            games.append(Game(path.parent.relative_to(split_root).as_posix(), family, path))
    if not games:
        raise ValueError(f"No recognized ALFWorld games in {split_root}")
    return games


def tagged_action(text: str) -> str | None:
    # Qwen's generation prompt can contain the opening <think> tag itself.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return None
    matches = ACTION.findall(text)
    if len(matches) != 1:
        return None
    action = " ".join(matches[0].lower().split())
    return action or None


def parse_action(text: str, admissible: tuple[str, ...]) -> str | None:
    action = tagged_action(text)
    return action if action in admissible else None


class Episode:
    def __init__(self, game: Game, max_steps: int):
        self.game = game
        self.max_steps = max_steps
        self.env = None

    @staticmethod
    def state(observation, info, done=False, reward=0.0):
        return State(
            observation,
            tuple(action for action in info["admissible_commands"] if action != "help"),
            bool(info["won"]),
            bool(done),
            float(reward),
        )

    def reset(self) -> State:
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

        self.close()
        env_id = textworld.gym.register_game(
            str(self.game.path),
            textworld.EnvInfos(won=True, admissible_commands=True),
            max_episode_steps=self.max_steps,
            wrappers=[AlfredDemangler()],
        )
        self.env = textworld.gym.make(env_id)
        observation, info = self.env.reset()
        return self.state(observation, info)

    def step(self, action: str) -> State:
        observation, reward, done, info = self.env.step(action)
        return self.state(observation, info, done, reward)

    def replay(self, steps: list[tuple[State, str]]) -> State:
        state = self.reset()
        for expected, action in steps:
            if state != expected or state.done:
                raise ValueError(f"Environment diverged during replay of {self.game.task_id}")
            state = self.step(action)
        return state

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None
