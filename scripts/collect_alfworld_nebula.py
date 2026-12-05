"""Download ready ALFWorld worker results from the project OSS prefix."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tarfile


def download(folder, ossutil, *, archive_timeout=90):
    plan = json.loads((folder / "plan.json").read_text())
    command = [ossutil, "cat", plan["status_object"]]
    status = subprocess.run(command, capture_output=True, text=True, timeout=20)
    if status.returncode:
        if "404" in status.stderr or "404" in status.stdout:
            return folder.name, "status_pending"
        return folder.name, "status_fetch_failed"
    detail, _ = json.JSONDecoder().raw_decode(status.stdout)
    (folder / "status.json").write_text(json.dumps(detail, indent=2) + "\n")
    stage = detail["stage"]
    if stage != "finished" or detail.get("exit_code") != 0:
        return folder.name, stage, detail.get("exit_code")

    archive = folder / "result.tar.gz"
    if not archive.exists():
        pending = archive.with_suffix(".pending")
        completed = subprocess.run(
            [ossutil, "cp", "-f", plan["result_object"], str(pending)], capture_output=True, timeout=archive_timeout
        )
        if completed.returncode:
            return folder.name, "archive_pending"
        pending.replace(archive)
    with tarfile.open(archive, "r:gz") as package:
        package.extractall(folder / "retrieved", filter="data")
    output = folder / "retrieved/output"
    status_file = json.loads((output / "bootstrap-status.json").read_text())
    if status_file["attempt_id"] != detail["attempt_id"] or status_file.get("exit_code") != 0:
        return folder.name, "archive_attempt_mismatch"
    return folder.name, "retrieved"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--ossutil", default="/usr/local/bin/ossutil")
    args = parser.parse_args()
    folders = sorted(p.parent for p in args.run_dir.glob("w*/receipt.json"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for summary in pool.map(lambda folder: download(folder, args.ossutil), folders):
            print(*summary, flush=True)


if __name__ == "__main__":
    main()
