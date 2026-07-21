"""Atomic artifact writers used by shard workers and post-processing jobs."""

from __future__ import annotations

import json
import os
import pickle
import shutil
import tempfile
from pathlib import Path
from typing import Any


def _atomic_replace(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    def write(handle) -> None:
        handle.write(
            (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )

    _atomic_replace(path, write)


def atomic_write_text(path: Path, value: str) -> None:
    _atomic_replace(path, lambda handle: handle.write(value.encode("utf-8")))


def atomic_pickle_dump(path: Path, value: Any) -> None:
    _atomic_replace(path, lambda handle: pickle.dump(value, handle))


def atomic_copy(source: Path, destination: Path) -> None:
    def write(handle) -> None:
        with source.open("rb") as source_handle:
            shutil.copyfileobj(source_handle, handle)

    _atomic_replace(destination, write)


def atomic_save_npy(path: Path, value: Any) -> None:
    import numpy as np

    _atomic_replace(path, lambda handle: np.save(handle, value, allow_pickle=False))


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
