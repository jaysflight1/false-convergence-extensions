"""Environment, storage, and GPU checks before expensive collection."""

from __future__ import annotations

import os
import shutil
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from .artifacts import sha256_file
from .config import ConfigError, experiment_root


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run_preflight(
    config: dict[str, Any],
    *,
    allow_repo_local: bool,
    require_gpu: bool,
) -> dict[str, Any]:
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": passed, "detail": detail})

    try:
        root = experiment_root(config, allow_repo_local=allow_repo_local)
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        add("artifact_root", True, str(root))
    except ConfigError as exc:
        root = Path.cwd()
        add("artifact_root", False, str(exc))

    expected_transformers = str(config["environment"]["transformers"])
    expected_python = str(config["environment"]["python"])
    actual_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    add(
        "python_version",
        actual_python == expected_python,
        f"expected={expected_python}, actual={actual_python}",
    )
    actual_transformers = _version("transformers")
    add(
        "transformers_version",
        actual_transformers == expected_transformers,
        f"expected={expected_transformers}, actual={actual_transformers}",
    )
    expected_torch = str(config["environment"]["torch"])
    actual_torch = _version("torch")
    add(
        "torch_version",
        bool(actual_torch and actual_torch.split("+")[0] == expected_torch),
        f"expected={expected_torch}, actual={actual_torch}",
    )

    required_gib = int(config["collection"]["required_free_gib"])
    try:
        free_gib = shutil.disk_usage(root).free / (1024**3)
        add("free_storage", free_gib >= required_gib, f"{free_gib:.1f} GiB free")
    except OSError as exc:
        add("free_storage", False, type(exc).__name__)

    add("hf_token", bool(os.environ.get("HF_TOKEN")), "set" if os.environ.get("HF_TOKEN") else "missing")
    add(
        "run_root_permissions",
        root.exists() and not bool(root.stat().st_mode & 0o077),
        oct(root.stat().st_mode & 0o777) if root.exists() else "missing",
    )

    container_path = os.environ.get("FC_CONTAINER")
    expected_container_sha = os.environ.get("FC_CONTAINER_SHA256")
    if container_path:
        path = Path(container_path).expanduser().resolve()
        add("container_exists", path.is_file(), str(path))
        if path.is_file():
            actual_container_sha = sha256_file(path)
            add(
                "container_digest",
                bool(expected_container_sha and actual_container_sha == expected_container_sha),
                f"sha256={actual_container_sha}",
            )

    if require_gpu:
        try:
            import torch

            expected_cuda = str(config["environment"]["cuda"])
            add(
                "cuda_toolkit_version",
                str(torch.version.cuda) == expected_cuda,
                f"expected={expected_cuda}, actual={torch.version.cuda}",
            )

            available = torch.cuda.is_available()
            add("cuda_available", available, str(available))
            count = torch.cuda.device_count() if available else 0
            add("gpu_count", count >= 1, str(count))
            add(
                "bf16_supported",
                bool(available and torch.cuda.is_bf16_supported()),
                str(bool(available and torch.cuda.is_bf16_supported())),
            )
            if available:
                memories = [
                    torch.cuda.get_device_properties(i).total_memory / (1024**3)
                    for i in range(count)
                ]
                add(
                    "gpu_memory",
                    max(memories, default=0) >= 75,
                    ", ".join(f"{value:.1f} GiB" for value in memories),
                )
        except Exception as exc:
            add("cuda_available", False, type(exc).__name__)

    return {
        "passed": all(check["passed"] for check in checks),
        "gpu_required": require_gpu,
        "checks": checks,
    }
