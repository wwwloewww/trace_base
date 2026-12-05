"""Evaluate each independent KV prefix against matched bare and LoRA scores."""

import argparse
import json
from pathlib import Path

from dormant_kv.alfworld_env import list_games
from summarize_alfworld_checkpoint import FAMILIES, read_results
from trace_base.evaluation import diagnostic_binary_summary


def scores(results, ids):
    return [{"task_id": task, "episode_seed": results[task]["seed"],
             "score": int(results[task]["success"])} for task in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--lora-summary", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    args = parser.parse_args()
    expected = {game.task_id: game.family for game in list_games(args.data_dir, "valid_seen")
                if game.family in FAMILIES}
    bare, bare_identity = read_results(args.baseline, expected)
    lora = json.loads(args.lora_summary.read_text())
    if (lora["model_revision"], lora["data_zip_sha256"], lora["seed"]) != bare_identity[:3]:
        raise ValueError("LoRA reference does not match the frozen bare baseline")
    report = {}
    for family in args.families:
        tasks = {task: kind for task, kind in expected.items() if kind == family}
        kv, identity = read_results(args.candidates / family.lower(), tasks, families=[family], adapter_key="kv_sha256")
        if identity[:3] != bare_identity[:3] or not identity[3]:
            raise ValueError(f"KV candidate and bare identity mismatch for {family}")
        for task in tasks:
            if kv[task]["turns"][0]["state"] != bare[task]["turns"][0]["state"]:
                raise ValueError(f"Initial environment state changed for {task}")
        paired = diagnostic_binary_summary(scores(bare, tasks), scores(kv, tasks), sorted(tasks),
                                           [bare_identity[2]], resamples=20_000)
        paired = {name: value for name, value in paired.items() if not name.startswith("replicate_")}
        lora_delta = lora["families"][family]["paired"]["delta"]
        threshold = 0.8 * lora_delta
        report[family] = {"checkpoint_sha256": identity[3], "successes": sum(row["success"] for row in kv.values()),
                          "lora_gain": lora_delta, "gain_threshold": threshold, "paired": paired,
                          "passes_observed_gate": (lora_delta > 0 and paired["delta"] >= threshold - 1e-12
                                                   and paired["paired_task_ci95"][0] > 0)}
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2)
    for family, result in report.items():
        print(family, result["successes"], result["paired"]["episodes"], result["paired"]["delta"],
              result["paired"]["paired_task_ci95"], result["passes_observed_gate"], flush=True)


if __name__ == "__main__":
    main()
