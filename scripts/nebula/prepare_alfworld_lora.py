"""Build an eight-GPU adapter bundle from a frozen train-only counterfactual index."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from prepare_alfworld_baseline import bind_transfer, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("think", "no-think"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--family", choices=("Clean", "Heat", "Cool", "PickTwo"),
                        help="Restrict training to one family")
    carrier = parser.add_mutually_exclusive_group()
    carrier.add_argument("--kv-reparam", action="store_true", help="Fit a projected KV prefix on the mixed pool")
    carrier.add_argument("--kv-residual", action="store_true", help="Fit a residual over a real prompt KV cache")
    parser.add_argument("--slots", type=int, default=16)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--save-steps", nargs="+", type=int, default=())
    parser.add_argument("--input-sha256")
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--base-kv-asset", type=Path)
    parser.add_argument("--matched-schedule", action="store_true",
                        help="Use the full mixed pool with matched epochs and record on-policy draws")
    args = parser.parse_args()
    if not re.fullmatch(r"trace-alfworld-(lora|kv)-[a-z0-9-]+", args.run_id):
        parser.error("Invalid adapter run ID")
    data = args.inputs.read_bytes()
    input_sha256 = hashlib.sha256(data).hexdigest()
    if (args.kv_reparam or args.kv_residual) and not args.input_sha256:
        parser.error("Projected and residual KV training require a frozen cohort SHA-256")
    if args.kv_reparam and args.family:
        parser.error("Projected KV training uses a mixed pool")
    if args.kv_residual and args.slots != 32:
        parser.error("Residual KV training requires 32 neutral prompt tokens")
    if args.input_sha256 and args.input_sha256 != input_sha256:
        parser.error("Training cohort SHA-256 mismatch")
    if args.anchors and (not args.matched_schedule or args.family or args.mode != 'no-think'):
        parser.error("Anchors are supported only for matched no-think mixed training")
    if args.replay or args.base_kv_asset:
        if not (args.replay and args.base_kv_asset and args.anchors and args.kv_residual):
            parser.error("Parent residual training requires a pinned parent asset, replay and anchors")
    if args.matched_schedule and (args.family or args.kv_reparam or not args.input_sha256 or args.updates < 1):
        parser.error("Matched training requires an SHA-pinned mixed pool and explicit updates")
    rows = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    if args.family:
        if not rows or any(row["family"] != args.family for row in rows):
            parser.error("KV training requires counterfactuals from one task family")
    elif len(rows) < (2 if args.replay else 8):
        parser.error("At least eight counterfactual rows are needed for mixed eight-GPU training")

    repo = Path(__file__).resolve().parents[2]
    args.run_dir.mkdir(parents=True, exist_ok=False)
    bundle = args.run_dir / "bundle"
    bundle.mkdir(mode=0o700)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(repo / "src/dormant_kv", bundle / "src/dormant_kv", ignore=ignore)
    shutil.copytree(repo / "src/trace_base", bundle / "src/trace_base", ignore=ignore)
    (bundle / "scripts/nebula").mkdir(parents=True)
    shutil.copy2(repo / "scripts/nebula/mi308x_alfworld_lora.py", bundle / "scripts/nebula/mi308x_smoke.py")
    (bundle / "counterfactuals.jsonl").write_bytes(data)
    bootstrap = (repo / "scripts/nebula/mi308x_oss_bootstrap.py").read_text()
    (bundle / "bootstrap.py").write_text(bootstrap.replace("timeout=2400", "timeout=28800"))
    spec = {"world_size": 8, "mode": args.mode, "epochs": args.epochs,
            "learning_rate": args.learning_rate, "seed": args.seed}
    if args.kv_reparam or args.kv_residual:
        spec.update(carrier="kv-residual" if args.kv_residual else "kv-reparam",
                    slots=args.slots, updates=args.updates, lambda_dorm=0,
                    warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio,
                    save_steps=args.save_steps, input_sha256=input_sha256)
    elif args.family:
        spec.update(carrier="kv-prefix", slots=args.slots, updates=args.updates, lambda_dorm=0)
    elif args.matched_schedule:
        spec.update(carrier="lora", updates=args.updates, warmup_steps=args.warmup_steps,
                    min_lr_ratio=args.min_lr_ratio, save_steps=args.save_steps, input_sha256=input_sha256)
    if args.matched_schedule:
        spec["matched_schedule"] = True
    if args.anchors:
        anchors = args.anchors.read_bytes()
        (bundle / "anchor-182.jsonl").write_bytes(anchors)
        spec["anchor_sha256"] = hashlib.sha256(anchors).hexdigest()
    extra_assets = {}
    if args.replay:
        replay = args.replay.read_bytes()
        (bundle / "replay-182.jsonl").write_bytes(replay)
        base = json.loads(args.base_kv_asset.read_text())
        if not base['object_key'].startswith('visual-intelligence/example-namespace/trace-base/alfworld/'):
            parser.error('The parent KV asset must be in the project ALFWorld OSS prefix')
        spec.update(replay_sha256=hashlib.sha256(replay).hexdigest(), base_kv_sha256=base['sha256'])
        extra_assets['parent-kv.safetensors'] = base
    if args.family:
        spec["family"] = args.family
    write_json(bundle / "alfworld-lora.json", spec)
    write_json(bundle / "cluster.json", {"worker": {"cpu": 6400, "gpu": 800, "memory": 393216}})
    plan = {**spec, "stage": spec.get("carrier", "lora"), "split": "train",
            "run_id": args.run_id, "bundle": str(bundle.resolve()), "examples": len(rows),
            "input_sha256": input_sha256}
    if spec.get("carrier", "lora") == "lora":
        plan["rank"] = 16
    bind_transfer(repo, bundle, plan, extra_assets)
    write_json(args.run_dir / "plan.json", plan)
    print(json.dumps(plan))


if __name__ == "__main__":
    main()
