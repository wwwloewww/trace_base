"""Summarize the complete paired ALFWorld decoding pilot from OSS results."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from dormant_kv.alfworld_env import list_games
from dormant_kv.baseline import select_pilot
from trace_base.evaluation import diagnostic_binary_summary


def group_metrics(rows):
    turns = [turn for row in rows for turn in row["turns"]]
    total_seconds = sum(turn["seconds"] for turn in turns)
    return {
        "episodes": len(rows),
        "successes": sum(row["success"] for row in rows),
        "terminations": dict(Counter(row["termination"] for row in rows)),
        "turns": len(turns),
        "valid_actions": sum(turn.get("admissible", turn["action"] is not None) for turn in turns),
        "truncated_turns": sum(turn["truncated"] for turn in turns),
        "median_episode_seconds": median(row["seconds"] for row in rows),
        "mean_turn_seconds": mean(turn["seconds"] for turn in turns),
        "tokens_per_second": sum(turn["token_count"] for turn in turns) / total_seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--think-run-dir", type=Path, help="Use a separate matched thinking-budget rerun")
    parser.add_argument("--per-family", type=int, default=2)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    games = select_pilot(list_games(args.data_dir, "valid_seen"), args.per_family, args.seed)
    expected = {game.task_id: game for game in games}
    by_mode = {False: {}, True: {}}
    for mode in ("no-think", "think"):
        root = args.think_run_dir if mode == "think" and args.think_run_dir else args.run_dir
        for path in sorted(root.glob(f"w*/retrieved/output/smoke/{mode}/*/*.json")):
            row = json.loads(path.read_text())
            task = row["task_id"]
            thinking = mode == "think"
            if task not in expected or task in by_mode[thinking]:
                raise ValueError(f"Unexpected or duplicate result: {mode} {task}")
            if (row["thinking"] is not thinking or row["seed"] != args.seed
                    or row["family"] != expected[task].family or type(row["success"]) is not bool):
                raise ValueError(f"Invalid result identity or score: {path}")
            by_mode[thinking][task] = row
    for thinking, rows in by_mode.items():
        if rows.keys() != expected.keys():
            raise ValueError(f"Missing results for thinking={thinking}: {sorted(expected.keys() - rows.keys())}")

    def scores(rows):
        return [{"task_id": row["task_id"], "episode_seed": row["seed"], "score": int(row["success"])}
                for row in rows.values()]

    paired = diagnostic_binary_summary(scores(by_mode[False]), scores(by_mode[True]), list(expected), [args.seed])
    paired = {key: value for key, value in paired.items() if not key.startswith("replicate_")}
    result = {"no_think": group_metrics(list(by_mode[False].values())),
              "think": group_metrics(list(by_mode[True].values())), "paired_think_minus_no_think": paired}
    output = (args.think_run_dir or args.run_dir) / "summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({**result, "paired_think_minus_no_think": {
        key: value for key, value in paired.items() if key != "per_task_delta"
    }}, indent=2))


if __name__ == "__main__":
    main()
