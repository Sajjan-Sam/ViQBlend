"""Fetch and verify the exact author revisions used in the experiments."""

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPOS = ROOT / "external"
MANIFEST = ROOT / "results/reproducibility.json"


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args])


def fetch(name, revision):
    target = REPOS / name
    if not (target / ".git").exists():
        if target.exists() and any(target.iterdir()):
            raise ValueError(f"Existing non-Git source directory: {target}")
        target.mkdir(parents=True, exist_ok=True)
        git(target, "init", "-q")
        git(target, "remote", "add", "origin", revision["repository"])
        git(target, "fetch", "--depth", "1", "origin", revision["commit"])
        # Ancillary author data can use Git LFS. Replay uses the pinned source files.
        git(target, "-c", "filter.lfs.process=", "-c", "filter.lfs.smudge=",
            "-c", "filter.lfs.clean=", "-c", "filter.lfs.required=false",
            "checkout", "-q", "--detach", "FETCH_HEAD")
    origin = git(target, "remote", "get-url", "origin").decode().strip().removesuffix(".git")
    head = git(target, "rev-parse", "HEAD").decode().strip()
    if origin != revision["repository"] or head != revision["commit"]:
        raise ValueError(f"Unexpected origin or commit for {name}: {origin}, {head}")
    print(name, head)


def check_pid_snapshot(record):
    target = REPOS / "PID_source"
    repository = REPOS / "PID"
    for entry in record["files"]:
        path = target / entry["path"]
        author = git(repository, "show", f"{record['commit']}:{entry['path']}")
        if hashlib.sha256(author).hexdigest() != entry["sha256"]:
            raise ValueError(f"Unexpected author source file: {entry['path']}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(author)
        if path.read_bytes() != author:
            raise ValueError(f"Local PID source differs from the author revision: {path}")


if __name__ == "__main__":
    manifest = json.loads(MANIFEST.read_text())
    for name, revision in manifest["repositories"].items():
        fetch(name, revision)
    check_pid_snapshot(manifest["PID_source_snapshot"])
