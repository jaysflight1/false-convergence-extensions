"""Validated experiment configuration and immutable experiment locks."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tomllib
from copy import deepcopy
from importlib import metadata
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a scientific invariant is missing or changed."""


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "qwen3_hle.toml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("rb") as handle:
        config = tomllib.load(handle)
    validate_config(config, require_revisions=False)
    config["_config_path"] = str(config_path)
    return config


def _require(config: dict[str, Any], section: str, key: str) -> Any:
    try:
        return config[section][key]
    except KeyError as exc:
        raise ConfigError(f"missing configuration value: {section}.{key}") from exc


def validate_config(config: dict[str, Any], *, require_revisions: bool) -> None:
    invariants = {
        ("model", "model_id"): "Qwen/Qwen3-32B",
        ("model", "dtype"): "bfloat16",
        ("model", "quantization"): "none",
        ("model", "trust_remote_code"): False,
        ("model", "enable_thinking"): False,
        ("protocol", "do_sample"): False,
        ("protocol", "max_rounds"): 5,
        ("protocol", "output_normalization"): "rstrip_ascii_horizontal_v1",
        ("dataset", "repo_id"): "cais/hle",
        ("dataset", "expected_items"): 2150,
        ("environment", "transformers"): "5.6.2",
    }
    for (section, key), expected in invariants.items():
        actual = _require(config, section, key)
        if actual != expected:
            raise ConfigError(
                f"confirmatory invariant {section}.{key} must be {expected!r}; "
                f"got {actual!r}"
            )

    shard_size = int(_require(config, "collection", "shard_size"))
    if shard_size <= 0:
        raise ConfigError("collection.shard_size must be positive")

    if require_revisions:
        for section, key in (
            ("model", "revision"),
            ("model", "tokenizer_revision"),
            ("dataset", "revision"),
        ):
            value = str(_require(config, section, key)).strip()
            if len(value) < 7:
                raise ConfigError(f"{section}.{key} must be an immutable revision")


def canonical_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return the scientific configuration without local filesystem fields."""
    return deepcopy({
        key: value
        for key, value in config.items()
        if not key.startswith("_")
    })


def config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(
        canonical_config(config), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def experiment_id(config: dict[str, Any]) -> str:
    name = str(_require(config, "experiment", "name"))
    return f"{name}-{config_hash(config)[:12]}"


def artifact_root(*, allow_repo_local: bool = False) -> Path:
    raw = os.environ.get("RUN_ROOT")
    root = Path(raw).expanduser().resolve() if raw else REPO_ROOT / "artifacts"
    if not allow_repo_local and (root == REPO_ROOT or REPO_ROOT in root.parents):
        raise ConfigError(
            "RUN_ROOT must be an absolute artifact directory outside the Git repository"
        )
    return root


def experiment_root(config: dict[str, Any], *, allow_repo_local: bool = False) -> Path:
    return artifact_root(allow_repo_local=allow_repo_local) / experiment_id(config)


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def environment_fingerprint() -> dict[str, Any]:
    packages = [
        "torch",
        "transformers",
        "numpy",
        "huggingface-hub",
        "openai",
        "scikit-learn",
    ]
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git_sha = "unknown"
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "git_sha": git_sha,
        "packages": {name: _package_version(name) for name in packages},
    }


def write_experiment_lock(
    config: dict[str, Any],
    path: str | Path,
    *,
    model_revision: str,
    tokenizer_revision: str,
    dataset_revision: str,
    manifest_sha256: str | None = None,
) -> dict[str, Any]:
    locked = canonical_config(config)
    locked["model"]["revision"] = model_revision
    locked["model"]["tokenizer_revision"] = tokenizer_revision
    locked["dataset"]["revision"] = dataset_revision
    validate_config(locked, require_revisions=True)
    payload = {
        "lock_schema_version": 1,
        "config": locked,
        "config_sha256": config_hash(locked),
        "manifest_sha256": manifest_sha256,
        "environment": environment_fingerprint(),
    }
    from .artifacts import atomic_write_json

    atomic_write_json(Path(path), payload)
    return payload


def load_experiment_lock(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        lock = json.load(handle)
    config = lock.get("config")
    if not isinstance(config, dict):
        raise ConfigError("experiment lock has no configuration")
    validate_config(config, require_revisions=True)
    if lock.get("config_sha256") != config_hash(config):
        raise ConfigError("experiment lock configuration hash mismatch")
    return lock
