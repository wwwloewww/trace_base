"""Compare adapter checkpoints on the same selected valid_seen games."""

import argparse
import json
from pathlib import Path

from dormant_kv.alfworld_env import list_games
from summarize_alfworld_baseline import group_metrics
from trace_base.evaluation import diagnostic_binary_summary


FAMILIES = ("Clean", "Heat", "Cool", "PickTwo")


def read_results(root, expected, mode="no-think", *, families=FAMILIES, adapter_key="lora_sha256"):
    runs = {}
    identities = set()
    for folder in sorted((path.parent for path in root.glob("w*/plan.json"))):
        plan = json.loads((folder / "plan.json").read_text())
        paths = sorted((folder / "retrieved/output/smoke" / mode).glob("*/*.json"))
        if not paths:
            continue
        if (plan["split"] != "valid_seen" or plan["modes"] != [mode]
                or plan["per_family"] != 0 or set(plan["families"]) != set(families)
                or not plan["environment_feedback"]):
            raise ValueError(f"Unexpected evaluation protocol in {folder}")
        thinking_cap = plan["max_think_tokens"] if mode == "think" else None
        identities.add((plan["model_revision"], plan["data_zip_sha256"], plan["seed"],
                        plan.get(adapter_key), thinking_cap))
        for path in paths:
            row = json.loads(path.read_text())
            task_id = row["task_id"]
            if (task_id in runs or task_id not in expected or row["family"] != expected[task_id]
                    or row["thinking"] is not (mode == "think") or row["seed"] != plan["seed"]
                    or type(row["success"]) is not bool):
                raise ValueError(f"Invalid score identity in {path}")
            runs[task_id] = row
    if runs.keys() != expected.keys() or len(identities) != 1:
        raise ValueError(f"Incomplete or mixed result set in {root}: {len(runs)}/{len(expected)}")
    return runs, identities.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--candidate-type", choices=("lora", "kv"), default="lora")
    parser.add_argument("--lora-reference", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", default="no-think", choices=("no-think", "think"))
    args = parser.parse_args()
    expected = {game.task_id: game.family for game in list_games(args.data_dir, "valid_seen")
                if game.family in FAMILIES}
    bare, bare_id = read_results(args.baseline, expected, args.mode)
    adapter_key = f"{args.candidate_type}_sha256"
    candidate, candidate_id = read_results(args.candidate, expected, args.mode, adapter_key=adapter_key)
    if (bare_id[:3] != candidate_id[:3] or bare_id[4] != candidate_id[4]
            or bare_id[3] is not None or not candidate_id[3]):
        raise ValueError("Expected a matched bare model and one specific adapter checkpoint")

    def metrics(tasks, reference):
        def scores(runs):
            return [{"task_id": task, "episode_seed": runs[task]["seed"], "score": int(runs[task]["success"])}
                    for task in tasks]

        paired = diagnostic_binary_summary(scores(reference), scores(candidate), tasks, [bare_id[2]], resamples=20000)
        paired = {key: value for key, value in paired.items() if not key.startswith("replicate_")}
        return {"reference": group_metrics([reference[task] for task in tasks]),
                "candidate": group_metrics([candidate[task] for task in tasks]), "paired": paired}

    def comparison(reference, label):
        for task in expected:
            if reference[task]["turns"][0]["state"] != candidate[task]["turns"][0]["state"]:
                raise ValueError(f"Initial environment state changed for {task}")
        overall = metrics(sorted(expected), reference)
        families = {family: metrics(sorted(task for task, f in expected.items() if f == family), reference)
                    for family in FAMILIES}
        for summary in (overall, *families.values()):
            summary[label] = summary.pop("reference")
        return {"overall": overall, "families": families}

    report = {"model_revision": bare_id[0], "data_zip_sha256": bare_id[1], "seed": bare_id[2],
              adapter_key: candidate_id[3], "mode": args.mode, "max_think_tokens": bare_id[4],
              **comparison(bare, "bare")}
    if args.lora_reference:
        lora, lora_id = read_results(args.lora_reference, expected, args.mode)
        if lora_id[:3] != bare_id[:3] or lora_id[4] != bare_id[4] or not lora_id[3]:
            raise ValueError("LoRA reference does not match the paired evaluation protocol")
        report["vs_lora"] = {"lora_sha256": lora_id[3], **comparison(lora, "lora")}
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
    overall = report["overall"]
    print(json.dumps({"scored_pairs": overall["paired"]["episodes"], "gain": overall["paired"]["delta"],
                      "paired_ci95": overall["paired"]["paired_task_ci95"],
                      "wins": overall["paired"]["wins"], "losses": overall["paired"]["losses"]}))


if __name__ == "__main__":
    main()
