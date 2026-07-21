"""Safe Slurm submission command construction."""

from __future__ import annotations

import shlex
import subprocess
import tomllib
from pathlib import Path
from typing import Any

from .config import REPO_ROOT


class SlurmError(ValueError):
    pass


def load_profile(name: str, path: Path | None = None) -> dict[str, Any]:
    profile_path = path or REPO_ROOT / "cluster" / "profiles.toml"
    with profile_path.open("rb") as handle:
        profiles = tomllib.load(handle).get("profiles", {})
    if name not in profiles:
        raise SlurmError(f"unknown Slurm profile: {name}")
    return profiles[name]


def build_submission_command(
    *,
    lock_path: Path,
    shard_count: int,
    profile_name: str,
    max_concurrent: int,
    mode: str,
    partition: str | None,
    account: str | None,
) -> list[str]:
    if mode not in {"pilot", "full"}:
        raise SlurmError("Slurm submission mode must be pilot or full")
    if max_concurrent <= 0:
        raise SlurmError("max_concurrent must be positive")
    profile = load_profile(profile_name)
    repo_root = REPO_ROOT.resolve()
    array = "0-0" if mode == "pilot" else f"0-{shard_count - 1}%{max_concurrent}"
    command = [
        "sbatch",
        f"--chdir={repo_root}",
        f"--array={array}",
        f"--gpus-per-task={profile['gpus_per_task']}",
        f"--cpus-per-task={profile['cpus_per_task']}",
        f"--mem={profile['memory']}",
        f"--time={profile['walltime']}",
        f"--export=ALL,FC_MODE={mode},FC_LIMIT=20,FC_LOCK={lock_path.resolve()},FC_REPO_ROOT={repo_root}",
    ]
    if partition:
        command.append(f"--partition={partition}")
    if account:
        command.append(f"--account={account}")
    command.append(str(REPO_ROOT / "cluster" / "slurm" / "collect.sbatch"))
    return command


def submit(command: list[str], *, dry_run: bool) -> int:
    if dry_run:
        print(shlex.join(command))
        return 0
    (REPO_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    return subprocess.run(command, check=False).returncode
