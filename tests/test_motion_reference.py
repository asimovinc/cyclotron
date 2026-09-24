"""Checks for the derived AMP motion reference."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source/isaac_asimov/isaac_asimov/tasks/locomotion/motions/policy_delay_walk_slow.npz"
REPAIRED = SOURCE.with_name("policy_delay_walk_slow_repaired.npz")
MIRRORED = SOURCE.with_name("policy_delay_walk_slow_repaired_mirrored.npz")
SCRIPT = ROOT / "scripts/prepare_motion_reference.py"
spec = importlib.util.spec_from_file_location("prepare_motion_reference", SCRIPT)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_repaired_mirrored_reference_is_balanced_and_within_ankle_range():
    with np.load(SOURCE, allow_pickle=False) as archive:
        original = {key: archive[key] for key in archive.files}
    repaired = module.repair_ankle_motion(original)
    mirrored = module.mirror_reference(repaired)
    restored = module.mirror_reference(mirrored)

    for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        np.testing.assert_allclose(restored[key], repaired[key], atol=1e-7)

    names = original["joint_names"].tolist()
    left = names.index("left_ankle_roll_joint")
    right = names.index("right_ankle_roll_joint")
    assert np.max(np.abs(repaired["joint_pos"][:, [left, right]])) <= 0.080001
    pitch_ids = [names.index(f"{side}_ankle_pitch_joint") for side in ("left", "right")]
    assert np.max(np.abs(repaired["joint_pos"][:, pitch_ids])) <= 0.340001
    np.testing.assert_allclose(repaired["joint_pos"][:, left], -mirrored["joint_pos"][:, right])
    np.testing.assert_allclose(repaired["joint_vel"][:, left], -mirrored["joint_vel"][:, right])
    np.testing.assert_allclose(
        np.mean(np.concatenate([repaired["joint_pos"], mirrored["joint_pos"]])[:, [left, right]], axis=0)[0],
        -np.mean(np.concatenate([repaired["joint_pos"], mirrored["joint_pos"]])[:, [left, right]], axis=0)[1],
        atol=1e-7,
    )

    for path, expected in ((REPAIRED, repaired), (MIRRORED, mirrored)):
        with np.load(path, allow_pickle=False) as packaged:
            for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
                np.testing.assert_array_equal(packaged[key], expected[key])
