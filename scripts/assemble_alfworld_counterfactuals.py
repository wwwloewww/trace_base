"""Freeze verified train-only rollback examples for LoRA SDFT."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--only-games", type=Path, help="JSON list of planned game IDs to assemble")
    args = parser.parse_args()
    selected = set(json.loads(args.only_games.read_text())) if args.only_games else None
    examples = []
    games = set()
    expected_games = set()
    totals = Counter()
    for shard in sorted(args.run_dir.glob("w*/plan.json")):
        spec = json.loads(shard.read_text())
        if spec["split"] != "train" or spec["stage"] != "collect":
            raise ValueError(f"Unexpected shard role: {shard}")
        planned = set(spec["game_ids"])
        if selected is not None:
            planned &= selected
        if not planned:
            continue
        expected_games.update(planned)
        for path in sorted((shard.parent / "retrieved/output/smoke").glob("*/*.json")):
            row = json.loads(path.read_text())
            task = row["task_id"]
            if selected is not None and task not in selected:
                continue
            attempts = row["attempts"]
            if task not in planned or task in games or not attempts or row["seed"] != spec["seed"]:
                raise ValueError(f"Duplicate or invalid rollout: {path}")
            games.add(task)
            family = attempts[0]["family"]
            totals[f"{family}_games"] += 1
            totals[f"{family}_root_successes"] += int(attempts[0]["success"])
            for flip in row["flips"]:
                parent = attempts[flip["parent"]]
                child = attempts[flip["attempt"]]
                if (attempts[0]["success"] or parent["success"] or not child["success"]
                        or not child["terminal_state"]["won"] or flip["terminal_reward"] != 1
                        or flip["task_id"] != task or flip["family"] != family
                        or flip["original_action"] == flip["corrected_action"]
                        or flip["corrected_action"] not in flip["admissible_actions"]):
                    raise ValueError(f"Invalid 0-to-1 evidence: {path}")
                totals[f"{family}_flips"] += 1
                examples.append(flip)
    if not games:
        raise ValueError("No collected training games")
    if selected is not None and expected_games != selected:
        raise ValueError("Selected games are not all in the collection plan")
    if games != expected_games:
        raise ValueError(f"Incomplete training results: {len(games)}/{len(expected_games)} games")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = "".join(json.dumps(example, ensure_ascii=False) + "\n" for example in examples)
    with args.output.open("x") as handle:
        handle.write(serialized)
    print(json.dumps({"games": len(games), "examples": len(examples), "per_family": dict(totals),
                      "sha256": hashlib.sha256(serialized.encode()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
