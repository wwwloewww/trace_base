"""Package a local ALFWorld baseline shard with signed OSS model and output URLs."""

import argparse
import configparser
import hashlib
import json
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import oss2

from dormant_kv.alfworld_env import list_games
from dormant_kv.counterfactual import collection_cohort


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def bind_transfer(repo, bundle, plan, extra_assets=None, *, include_model=True):
    credentials = configparser.ConfigParser()
    credentials.read(Path.home() / ".ossutilconfig")
    auth = credentials["Credentials"]
    manifest = json.loads((repo / "manifests/student_assets_oss.json").read_text())
    bucket = oss2.Bucket(oss2.Auth(auth["accesskeyid"], auth["accesskeysecret"]),
                         "https://oss-cn-zhangjiakou.aliyuncs.com", manifest["bucket"])
    prefix = f"visual-intelligence/example-namespace/trace-base/alfworld/{plan['run_id']}/"
    model_assets = manifest["files"] if include_model else {}
    assets = {**model_assets, **(extra_assets or {})}
    transfer = {"api_base_url": "", "assets": {
        name: {"url": bucket.sign_url("GET", item["object_key"], 86400),
               "size": item["size"], "sha256": item["sha256"]}
        for name, item in assets.items()
    }}
    plan["model_revision"] = manifest["revision"]
    for field, filename, content_type in [
        ("status", "status.json", "application/json"),
        ("result", "result.tar.gz", "application/octet-stream"),
        ("worker_diagnostic", "worker-diagnostic.json", "application/json"),
    ]:
        transfer[f"{field}_put"] = bucket.sign_url("PUT", prefix + filename, 86400,
                                                   headers={"Content-Type": content_type})
        plan[f"{field}_object"] = f"oss://{manifest['bucket']}/{prefix}{filename}"
    private = bundle / "private-transfer.json"
    write_json(private, transfer)
    private.chmod(0o600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--textworld-source", type=Path, required=True,
                        help="Extracted upstream TextWorld 1.8.0 source distribution")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--per-family", type=int, default=2)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--modes", nargs="+", choices=("no-think", "think"), default=["no-think", "think"])
    parser.add_argument("--collect", action="store_true", help="Collect rollback trajectories from train")
    parser.add_argument("--families", nargs="+", choices=("Clean", "Cool", "Heat", "PickTwo"))
    parser.add_argument("--max-branches", type=int, default=100)
    parser.add_argument("--environment-feedback", action="store_true")
    parser.add_argument("--max-think-tokens", type=int, default=512)
    parser.add_argument("--lora-asset", type=Path, help="JSON containing object_key, size and sha256 of the adapter")
    parser.add_argument("--kv-asset", type=Path, help="JSON containing a KV prefix asset for the selected families")
    parser.add_argument("--fusion-asset", type=Path, help="JSON containing a frozen fusion carrier")
    parser.add_argument("--exclude-train-games", type=Path, help="JSON list of previously collected train game IDs")
    parser.add_argument("--sample-branches", action="store_true")
    parser.add_argument("--dependencies-asset", type=Path)
    parser.add_argument("--build-dependencies", action="store_true")
    parser.add_argument("--export-kv-init", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"trace-alfworld-[a-z0-9-]+", args.run_id):
        parser.error("Invalid run ID")
    if args.per_family < 0 or args.max_think_tokens < 1 or not 0 <= args.shard < args.shards:
        parser.error("Invalid pilot or shard selection")
    if args.collect and (len(args.modes) != 1 or not args.per_family or not args.families):
        parser.error("Collection requires one chosen decoding mode, families and a positive sample count")
    if args.collect and (args.lora_asset or args.fusion_asset):
        parser.error("Rollback collection supports the bare model or one fixed KV checkpoint")
    if sum(bool(item) for item in (args.lora_asset, args.kv_asset, args.fusion_asset)) > 1:
        parser.error("Evaluate a single carrier at a time")
    if args.build_dependencies and (args.collect or args.lora_asset or args.kv_asset or args.fusion_asset or args.dependencies_asset):
        parser.error("Dependency preparation does not run an experiment")
    if args.export_kv_init and (args.build_dependencies or args.collect or args.lora_asset
                               or args.kv_asset or args.fusion_asset or args.dependencies_asset):
        parser.error("Zero-residual export only uses the model assets")
    if not args.collect and (args.exclude_train_games or args.sample_branches):
        parser.error("Rollback controls require --collect")
    asset = args.lora_asset or args.kv_asset or args.fusion_asset
    adapter = json.loads(asset.read_text()) if asset else None
    dependencies = json.loads(args.dependencies_asset.read_text()) if args.dependencies_asset else None
    if args.kv_asset or args.fusion_asset:
        adapter_families = adapter["families"] if "families" in adapter else [adapter["family"]]
        if args.families != adapter_families:
            parser.error("Evaluation families must match the KV asset")
    project_prefix = "visual-intelligence/example-namespace/trace-base/alfworld/"
    if any(item and not item["object_key"].startswith(project_prefix) for item in (adapter, dependencies)):
        parser.error("The assets must be in the project's ALFWorld OSS prefix")
    tw = args.textworld_source / "textworld"
    if not (tw / "envs/pddl/pddl.py").is_file() or "1.8.0" not in (tw / "version.py").read_text():
        parser.error("The worker uses TextWorld 1.8.0 PDDL source")

    repo = Path(__file__).resolve().parents[2]
    args.run_dir.mkdir(parents=True, exist_ok=False)
    bundle = args.run_dir / "bundle"
    bundle.mkdir(mode=0o700)
    shutil.copytree(repo / "src/dormant_kv", bundle / "src/dormant_kv", ignore=shutil.ignore_patterns("__pycache__"))
    if (adapter and not args.fusion_asset) or args.export_kv_init:
        lora_package = bundle / "src/trace_base"
        lora_package.mkdir()
        module = "kv_prefix.py" if args.kv_asset or args.export_kv_init else "lora.py"
        for name in ("__init__.py", module):
            shutil.copy2(repo / "src/trace_base" / name, lora_package / name)
    shutil.copytree(tw, bundle / "thirdparty/textworld",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "I7*", "inform7-6M62"))
    shutil.copy2(args.textworld_source / "requirements.txt", bundle / "thirdparty/textworld-requirements.txt")
    shutil.copy2(args.textworld_source / "LICENSE.txt", bundle / "thirdparty/TextWorld-LICENSE")
    (bundle / "scripts/nebula").mkdir(parents=True)
    shutil.copy2(repo / "scripts/nebula/mi308x_alfworld_baseline.py", bundle / "scripts/nebula/mi308x_smoke.py")
    bootstrap = (repo / "scripts/nebula/mi308x_oss_bootstrap.py").read_text()
    (bundle / "bootstrap.py").write_text(bootstrap.replace("timeout=2400", "timeout=28800"))
    write_json(bundle / "cluster.json", {"worker": {"cpu": 1600, "gpu": 100, "memory": 98304}})
    if args.export_kv_init:
        spec = {"stage": "export-kv-init"}
        write_json(bundle / "alfworld-run.json", spec)
        plan = {**spec, "run_id": args.run_id, "bundle": str(bundle.resolve())}
        bind_transfer(repo, bundle, plan)
        write_json(args.run_dir / "plan.json", plan)
        print(json.dumps(plan))
        return
    if args.build_dependencies:
        spec = {"stage": "build-dependencies"}
        write_json(bundle / "alfworld-run.json", spec)
        plan = {**spec, "run_id": args.run_id, "bundle": str(bundle.resolve())}
        bind_transfer(repo, bundle, plan, include_model=False)
        write_json(args.run_dir / "plan.json", plan)
        print(json.dumps(plan))
        return
    split = "train" if args.collect else "valid_seen"
    selected_ids = None
    if args.collect:
        excluded = set(json.loads(args.exclude_train_games.read_text())) if args.exclude_train_games else set()
        available = [game for game in list_games(args.data_dir, split) if game.task_id not in excluded]
        cohort = collection_cohort(available, args.families, args.per_family, args.seed)
        shard_games = cohort[args.shard :: args.shards]
        games = [game.path for game in shard_games]
        selected_ids = [game.task_id for game in shard_games]
    else:
        games = sorted((args.data_dir / split).glob("*/*/game.tw-pddl"))
    data_archive = bundle / "alfworld-games.zip"
    with ZipFile(data_archive, "w", compression=ZIP_DEFLATED) as archive:
        if not games:
            raise ValueError(f"Empty ALFWorld {split} shard")
        for game in games:
            archive.write(game, game.relative_to(args.data_dir))
    spec = {"per_family": args.per_family, "seed": args.seed, "modes": args.modes,
            "shards": args.shards, "shard": args.shard, "families": args.families,
            "stage": "collect" if args.collect else "baseline", "max_branches": args.max_branches,
            "game_ids": selected_ids, "environment_feedback": args.environment_feedback,
            "sample_branches": args.sample_branches,
            "max_think_tokens": args.max_think_tokens,
            "lora_sha256": adapter["sha256"] if args.lora_asset else None,
            "kv_sha256": adapter["sha256"] if args.kv_asset else None,
            "fusion_sha256": adapter["sha256"] if args.fusion_asset else None,
            "dependencies_sha256": dependencies["sha256"] if dependencies else None}
    write_json(bundle / "alfworld-run.json", spec)

    plan = {**spec, "run_id": args.run_id, "bundle": str(bundle.resolve()),
            "split": split, "textworld_version": "1.8.0",
            "data_zip_sha256": hashlib.sha256(data_archive.read_bytes()).hexdigest()}
    adapter_name = ("kv-prefix.safetensors" if args.kv_asset else
                    "fusion.safetensors" if args.fusion_asset else "lora.safetensors")
    extra_assets = {adapter_name: adapter} if adapter else {}
    if dependencies:
        extra_assets["alfworld-python.tar.gz"] = dependencies
    bind_transfer(repo, bundle, plan, extra_assets)
    write_json(args.run_dir / "plan.json", plan)
    print(json.dumps(plan))


if __name__ == "__main__":
    main()
