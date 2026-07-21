"""Deterministic collection shard planning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json


class ShardError(ValueError):
    pass


def make_shard_plan(rows: list[dict[str, Any]], shard_size: int) -> dict[str, Any]:
    if shard_size <= 0:
        raise ShardError("shard size must be positive")
    shards = []
    for shard_id, start in enumerate(range(0, len(rows), shard_size)):
        subset = rows[start : start + shard_size]
        shards.append(
            {
                "shard_id": shard_id,
                "start": start,
                "end": start + len(subset),
                "count": len(subset),
                "run_ids": [row["run_id"] for row in subset],
            }
        )
    plan = {
        "shard_plan_schema_version": 1,
        "item_count": len(rows),
        "shard_size": shard_size,
        "shard_count": len(shards),
        "shards": shards,
    }
    validate_shard_plan(plan, [row["run_id"] for row in rows])
    return plan


def validate_shard_plan(plan: dict[str, Any], expected_run_ids: list[str]) -> None:
    flattened = []
    for expected_shard, shard in enumerate(plan.get("shards", [])):
        if shard.get("shard_id") != expected_shard:
            raise ShardError("shard IDs must be contiguous and zero-based")
        if shard.get("count") != len(shard.get("run_ids", [])):
            raise ShardError(f"shard {expected_shard} count mismatch")
        flattened.extend(shard["run_ids"])
    if flattened != expected_run_ids:
        raise ShardError("shard plan does not cover the manifest exactly once in order")


def write_shard_plan(path: Path, rows: list[dict[str, Any]], shard_size: int) -> dict[str, Any]:
    plan = make_shard_plan(rows, shard_size)
    atomic_write_json(path, plan)
    return plan


def load_shard_plan(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())
