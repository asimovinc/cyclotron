# Copyright (c) 2026, Menlo Research.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Pure helpers for walking-induced fall archives and get-up reset caches.

The simulator owns collection.  This module owns the durable boundary after a
fall has been observed: episode-level train/evaluation assignment, pose
deduplication, and atomic ``torch.save`` artifacts.  It deliberately imports no
Isaac Lab modules so the data contract can be tested without starting Kit.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable

import torch

ARCHIVE_FORMAT_VERSION = 1
FALLEN_CACHE_FORMAT_VERSION = 1


def canonical_quaternion(quaternion: torch.Tensor) -> torch.Tensor:
    """Return an equivalent quaternion whose first non-zero component is positive."""
    quaternion = quaternion.detach().cpu().float().clone()
    for component in quaternion:
        value = float(component)
        if abs(value) < 1.0e-8:
            continue
        if value < 0.0:
            quaternion.neg_()
        break
    return quaternion


def episode_split(seed: int, episode_id: int, heldout_fraction: float) -> str:
    """Assign a complete fall episode to one stable split.

    The hash is independent of collection order and Python's process-randomized
    ``hash()``.  Every snapshot and the settled state from one fall therefore
    stay together even when archives from several jobs are merged later.
    """
    if not 0.0 <= heldout_fraction < 1.0:
        raise ValueError("heldout_fraction must be in [0, 1)")
    if heldout_fraction == 0.0:
        return "train"

    digest = hashlib.blake2b(f"{seed}:{episode_id}".encode(), digest_size=8).digest()
    bucket = int.from_bytes(digest, "big") / float(2**64)
    return "heldout" if bucket < heldout_fraction else "train"


def pose_key(
    record: dict,
    *,
    root_height_resolution: float = 0.02,
    quaternion_resolution: float = 0.04,
    joint_resolution: float = 0.05,
) -> tuple[int, ...]:
    """Quantize the recovery-relevant pose for near-duplicate rejection.

    World x/y and yaw are intentionally absent: get-up resets randomize them and
    they do not describe a different body arrangement.  Velocities are absent
    because settled-cache acceptance already bounds them close to zero.
    """
    if root_height_resolution <= 0.0 or quaternion_resolution <= 0.0 or joint_resolution <= 0.0:
        raise ValueError("pose resolutions must be positive")

    root_height = torch.as_tensor(record["root_height"]).reshape(1).float()
    root_quat = canonical_quaternion(torch.as_tensor(record["root_quat"]))
    joint_pos = torch.as_tensor(record["joint_pos"]).detach().cpu().float()
    quantized = torch.cat(
        [
            torch.round(root_height / root_height_resolution),
            torch.round(root_quat / quaternion_resolution),
            torch.round(joint_pos / joint_resolution),
        ]
    ).to(torch.int64)
    return (int(record["label"]), *quantized.tolist())


def deduplicate_settled(records: Iterable[dict]) -> tuple[list[dict], int]:
    """Keep the first state in each quantized pose bin, preserving input order."""
    unique: list[dict] = []
    seen: set[tuple[int, ...]] = set()
    rejected = 0
    for record in records:
        key = pose_key(record)
        if key in seen:
            rejected += 1
            continue
        seen.add(key)
        unique.append(record)
    return unique, rejected


def build_fallen_cache(records: list[dict], joint_names: list[str], categories: tuple[str, ...], meta: dict) -> dict:
    """Build the v1 cache consumed by ``getup.mdp.reset_fallen_state``."""
    if not records:
        raise ValueError("cannot build a fallen-state cache without records")

    def stack(name: str, *, dtype=None) -> torch.Tensor:
        value = torch.stack([torch.as_tensor(record[name]).detach().cpu() for record in records])
        return value.to(dtype=dtype) if dtype is not None else value

    labels = torch.tensor([int(record["label"]) for record in records], dtype=torch.int8)
    provenance = {
        "episode_id": torch.tensor([int(record["episode_id"]) for record in records], dtype=torch.int64),
        "disturbance": torch.tensor([int(record["disturbance_id"]) for record in records], dtype=torch.int8),
        "command": stack("command", dtype=torch.float32),
        "root_speed": torch.tensor([float(record["root_speed"]) for record in records], dtype=torch.float32),
        "root_ang_speed": torch.tensor([float(record["root_ang_speed"]) for record in records], dtype=torch.float32),
        "min_bottom": torch.tensor([float(record["min_bottom"]) for record in records], dtype=torch.float32),
    }
    return {
        "version": FALLEN_CACHE_FORMAT_VERSION,
        "joint_names": list(joint_names),
        "categories": tuple(categories),
        "root_height": torch.tensor([float(record["root_height"]) for record in records], dtype=torch.float32),
        "root_quat": stack("root_quat", dtype=torch.float32),
        "joint_pos": stack("joint_pos", dtype=torch.float32),
        "joint_vel": stack("joint_vel", dtype=torch.float32),
        "label": labels,
        # The legacy synthetic builder stores a spawn recipe here.  The reset
        # loader does not consume it, but keeping the field makes cache
        # inspection tools work; values identify the disturbance recipe.
        "seed_type": provenance["disturbance"].clone(),
        "features": provenance,
        "meta": dict(meta),
    }


def save_torch_atomic(path: str, payload: dict) -> None:
    """Replace one artifact only after ``torch.save`` completed successfully."""
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)
