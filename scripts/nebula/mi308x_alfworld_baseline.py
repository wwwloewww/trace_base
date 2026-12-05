"""Install the CPU environment and run the paired ALFWorld baseline on MI308X."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from zipfile import ZipFile


def install_dependencies(repo, dependencies):
    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
           "--retries", "2", "--timeout", "30", "--target", str(dependencies)]
    subprocess.run([*pip, "-r", str(repo / "thirdparty/textworld-requirements.txt"),
                    "fast-downward-textworld==20.6.4"], check=True)
    subprocess.run([*pip, "--no-deps", "alfworld==0.4.2"], check=True)


def export_kv_initialization(model_dir, output_dir):
    import torch
    from safetensors.torch import save_file

    from dormant_kv.baseline import QwenPolicy
    from dormant_kv.residual_kv import NEUTRAL_PROMPT, ResidualKVPrefix, neutral_prompt_ids

    policy = QwenPolicy(model_dir)
    token_ids = neutral_prompt_ids(policy.tokenizer, 32)
    prefix = ResidualKVPrefix(policy.model, torch.tensor([token_ids], device=policy.model.device))
    output_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        if any(torch.count_nonzero(p) for p in prefix.adapter_state().values()):
            raise ValueError("Step-zero export requires exact zero residuals")
        state = prefix.materialize()
        if not (torch.equal(state["keys"], prefix.initial_keys)
                and torch.equal(state["values"], prefix.initial_values)):
            raise ValueError("Step-zero export does not match the native prompt cache")
        save_file({key: value.cpu().contiguous() for key, value in state.items()},
                  output_dir / "kv-prefix-step-000000.safetensors")
    (output_dir / "initialization.json").write_text(json.dumps({
        "step": 0, "prefix_init_text": NEUTRAL_PROMPT, "prefix_init_token_ids": token_ids,
        "prefix_init_shape": list(prefix.initial_keys.shape), "zero_residual": True,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--api-base-url", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()
    spec = json.loads((args.repo_dir / "alfworld-run.json").read_text())
    if spec["stage"] == "export-kv-init":
        export_kv_initialization(args.model_dir, args.output_dir)
        return
    scratch = args.model_dir.parent
    data = scratch / "alfworld-data"
    dependencies = scratch / "alfworld-python"
    if spec["stage"] == "build-dependencies":
        install_dependencies(args.repo_dir, dependencies)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.output_dir / "alfworld-python.tar.gz", "w:gz", compresslevel=1) as archive:
            archive.add(dependencies, arcname="alfworld-python")
        return
    with ZipFile(args.repo_dir / "alfworld-games.zip") as archive:
        archive.extractall(data)
    if spec.get("dependencies_sha256"):
        with tarfile.open(args.model_dir / "alfworld-python.tar.gz", "r:gz") as archive:
            archive.extractall(scratch, filter="data")
    else:
        install_dependencies(args.repo_dir, dependencies)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(args.repo_dir / "thirdparty"), str(dependencies), str(args.repo_dir / "src")]
    )
    env["ALFWORLD_DATA"] = str(data)
    if spec["stage"] == "fusion-calibrate":
        subprocess.run([sys.executable, "-m", "dormant_kv.calibrate_fusion", "--data-dir", str(data),
                        "--model-dir", str(args.model_dir), "--output-dir", str(args.output_dir),
                        "--spec", str(args.repo_dir / "alfworld-run.json")], env=env, check=True)
        return
    collect = spec["stage"] == "collect"
    module = "dormant_kv.counterfactual" if collect else "dormant_kv.baseline"
    command = [sys.executable, "-m", module, "--data-dir", str(data),
               "--model-dir", str(args.model_dir), "--output-dir", str(args.output_dir),
               "--per-family", str(spec["per_family"]), "--seed", str(spec["seed"]),
               "--shards", str(spec["shards"]), "--shard", str(spec["shard"])]
    if collect:
        command.extend(["--mode", *spec["modes"], "--max-branches", str(spec["max_branches"]),
                        "--max-think-tokens", str(spec["max_think_tokens"]), "--game-ids", *spec["game_ids"]])
        if spec.get("sample_branches"):
            command.append("--sample-branches")
        if spec.get("kv_sha256"):
            command.extend(["--kv-checkpoint", str(args.model_dir / "kv-prefix.safetensors")])
    else:
        command.extend(["--modes", *spec["modes"], "--max-think-tokens", str(spec["max_think_tokens"])])
        if spec["environment_feedback"]:
            command.append("--environment-feedback")
        if spec["lora_sha256"]:
            command.extend(["--lora-checkpoint", str(args.model_dir / "lora.safetensors")])
        if spec.get("kv_sha256"):
            command.extend(["--kv-checkpoint", str(args.model_dir / "kv-prefix.safetensors")])
        if spec.get("fusion_sha256"):
            command.extend(["--fusion-checkpoint", str(args.model_dir / "fusion.safetensors")])
    if spec["families"]:
        command.extend(["--families", *spec["families"]])
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
