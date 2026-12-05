"""Train an adapter with one process per reserved MI308X device."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--api-base-url", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()
    spec_path = args.repo_dir / "alfworld-lora.json"
    spec = json.loads(spec_path.read_text())
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               "--nproc-per-node", str(spec["world_size"]), "--module"]
    if spec.get("stage") in ("sequential", "sink-frozen"):
        module = "train_sequential_lora" if spec["stage"] == "sequential" else "train_sink_frozen"
        subprocess.run([*command, f"dormant_kv.{module}",
                        "--model-dir", str(args.model_dir), "--spec", str(spec_path),
                        "--output", str(args.output_dir)], check=True)
        return
    command.extend(["dormant_kv.train_lora",
               "--model-dir", str(args.model_dir), "--inputs", str(args.repo_dir / "counterfactuals.jsonl"),
               "--output", str(args.output_dir), "--mode", spec["mode"], "--epochs", str(spec["epochs"]),
               "--learning-rate", str(spec["learning_rate"]), "--seed", str(spec["seed"])])
    if "carrier" in spec:
        command.extend(["--carrier", spec["carrier"], "--updates", str(spec["updates"])])
        if "slots" in spec:
            command.extend(["--slots", str(spec["slots"])])
    if spec.get("family"):
        command.extend(["--family", spec["family"]])
    if spec.get("carrier") in ("kv-reparam", "kv-residual", "lora"):
        command.extend(["--warmup-steps", str(spec["warmup_steps"]), "--min-lr-ratio", str(spec["min_lr_ratio"]),
                        "--input-sha256", spec["input_sha256"]])
        if spec["save_steps"]:
            command.extend(["--save-steps", *map(str, spec["save_steps"])])
    if spec.get("matched_schedule"):
        command.extend(["--include-partial-batch", "--record-draws"])
    if spec.get("anchor_sha256"):
        command.extend(["--anchor-inputs", str(args.repo_dir / "anchor-182.jsonl"),
                        "--anchor-sha256", spec["anchor_sha256"]])
    if spec.get("replay_sha256"):
        command.extend(["--replay-inputs", str(args.repo_dir / "replay-182.jsonl"),
                        "--replay-sha256", spec["replay_sha256"],
                        "--base-kv", str(args.model_dir / "parent-kv.safetensors"),
                        "--base-kv-sha256", spec["base_kv_sha256"]])
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
