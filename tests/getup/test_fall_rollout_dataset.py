"""CPU-only checks for walking-induced fall artifact ownership."""

from __future__ import annotations

import torch

from scripts.getup.fall_rollout_dataset import (
    build_fallen_cache,
    canonical_quaternion,
    deduplicate_settled,
    episode_split,
    pose_key,
)


def _record(episode_id: int, *, quaternion=None, joint_offset: float = 0.0) -> dict:
    return {
        "episode_id": episode_id,
        "disturbance_id": episode_id % 3,
        "command": torch.tensor([0.5, 0.0, 0.0]),
        "root_height": 0.18,
        "root_quat": torch.tensor(quaternion or [0.7, 0.0, 0.7, 0.0]),
        "joint_pos": torch.tensor([0.1 + joint_offset, -0.2]),
        "joint_vel": torch.tensor([0.01, -0.01]),
        "label": 0,
        "root_speed": 0.02,
        "root_ang_speed": 0.03,
        "min_bottom": -0.001,
    }


def test_episode_split_keeps_every_frame_from_one_fall_together():
    """Repeated split decisions for one fall remain stable across collection jobs."""
    assignments = {episode_split(17, 42, 0.2) for _ in range(20)}
    assert assignments == {episode_split(17, 42, 0.2)}
    assert episode_split(17, 42, 0.0) == "train"


def test_quaternion_sign_does_not_create_a_second_pose():
    """Equivalent q and -q orientations collapse into one deduplication bin."""
    positive = _record(1, quaternion=[0.7, 0.0, 0.7, 0.0])
    negative = _record(2, quaternion=[-0.7, 0.0, -0.7, 0.0])
    assert torch.equal(canonical_quaternion(positive["root_quat"]), canonical_quaternion(negative["root_quat"]))
    assert pose_key(positive) == pose_key(negative)
    unique, rejected = deduplicate_settled([positive, negative])
    assert [record["episode_id"] for record in unique] == [1]
    assert rejected == 1


def test_pose_deduplication_keeps_materially_different_joint_arrangements():
    """A distinct limb arrangement survives even when root pose and label match."""
    original = _record(1)
    different = _record(2, joint_offset=0.11)
    unique, rejected = deduplicate_settled([original, different])
    assert [record["episode_id"] for record in unique] == [1, 2]
    assert rejected == 0


def test_cache_preserves_episode_and_disturbance_provenance():
    """Derived reset caches keep enough provenance to audit their source fall."""
    records = [_record(8), _record(9, joint_offset=0.11)]
    cache = build_fallen_cache(records, ["joint_a", "joint_b"], ("supine", "prone"), {"builder": "test"})
    assert cache["version"] == 1
    assert cache["root_quat"].shape == (2, 4)
    assert cache["joint_pos"].shape == (2, 2)
    assert cache["features"]["episode_id"].tolist() == [8, 9]
    assert cache["features"]["disturbance"].tolist() == [2, 0]
    assert cache["meta"]["builder"] == "test"


def test_invalid_split_and_empty_cache_fail_closed():
    """Malformed split ratios and empty outputs cannot silently create unusable artifacts."""
    for invalid in (-0.1, 1.0, 1.1):
        try:
            episode_split(1, 1, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"heldout_fraction={invalid} should fail")

    try:
        build_fallen_cache([], [], (), {})
    except ValueError:
        pass
    else:
        raise AssertionError("empty cache should fail")
