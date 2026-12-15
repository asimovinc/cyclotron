# Copyright (c) 2026, Menlo Research.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""HumanUP-derived Asimov-1 get-up reference terms.

The checked-in reference is not sent to the actuators.  It is exposed to the
policy and used as a dense tracking objective while the normal zero-assist
physics remains authoritative.  A rollout is accepted only by the ordinary
feet-only stable-standing gate.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import isaaclab.utils.math as math_utils

from .limp import set_limp_mask
from .resets import CATEGORY_INDEX, _terrain_height, get_collision_spheres, get_state, ground_penetration
from .state import torso_tilt


REFERENCE_PATH = Path(__file__).resolve().parents[1] / "references" / "asimov1_humanup_getup.npz"
REFERENCE_DURATION_S = 8.0


@lru_cache(maxsize=1)
def load_reference() -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Load the immutable, provenance-pinned reference from the package."""
    with np.load(REFERENCE_PATH, allow_pickle=False) as data:
        joint_pos = data["joint_pos"].astype(np.float32, copy=True)
        height_progress = data["height_progress"].astype(np.float32, copy=True)
        joint_names = tuple(str(name) for name in data["joint_names"].tolist())
    if joint_pos.shape != (58, 23) or height_progress.shape != (58,):
        raise ValueError(f"unexpected get-up reference shape: {joint_pos.shape}, {height_progress.shape}")
    return joint_pos, height_progress, joint_names


def _reference_tensors(env) -> tuple[torch.Tensor, torch.Tensor, tuple[str, ...]]:
    cached = getattr(env, "_asimov_getup_reference", None)
    if cached is None:
        joint_pos, height_progress, joint_names = load_reference()
        cached = (
            torch.as_tensor(joint_pos, device=env.device),
            torch.as_tensor(height_progress, device=env.device),
            joint_names,
        )
        env._asimov_getup_reference = cached
    return cached


def reference_phase(env, duration_s: float = REFERENCE_DURATION_S) -> torch.Tensor:
    """Normalized reference clock in ``[0, 1]``, held at one after the rise."""
    phase = env.episode_length_buf.float() * float(env.step_dt) / duration_s
    return phase.clamp(0.0, 1.0).unsqueeze(-1)


def _interpolated_reference(env, duration_s: float = REFERENCE_DURATION_S) -> tuple[torch.Tensor, torch.Tensor]:
    joint_pos, height_progress, _ = _reference_tensors(env)
    frame = reference_phase(env, duration_s).squeeze(-1) * (joint_pos.shape[0] - 1)
    lo = frame.floor().long()
    hi = (lo + 1).clamp(max=joint_pos.shape[0] - 1)
    alpha = (frame - lo).unsqueeze(-1)
    target_joint = joint_pos[lo] * (1.0 - alpha) + joint_pos[hi] * alpha
    target_height_progress = height_progress[lo] * (1.0 - alpha.squeeze(-1)) + height_progress[hi] * alpha.squeeze(-1)
    return target_joint, target_height_progress


def reference_joint_target(env, asset_name: str = "robot", duration_s: float = REFERENCE_DURATION_S) -> torch.Tensor:
    """Current desired joint positions in the robot's runtime joint order."""
    target, _ = _interpolated_reference(env, duration_s)
    _, _, names = _reference_tensors(env)
    robot = env.scene[asset_name]
    joint_ids = robot.find_joints(list(names), preserve_order=True)[0]
    if tuple(robot.joint_names[i] for i in joint_ids) != names:
        raise ValueError("Asimov runtime joint order no longer matches the checked-in get-up reference")
    return target


def reference_joint_error_obs(env, asset_name: str = "robot", duration_s: float = REFERENCE_DURATION_S) -> torch.Tensor:
    """Target minus measured joint position; the actor may deviate whenever contacts demand it."""
    robot = env.scene[asset_name]
    target = reference_joint_target(env, asset_name, duration_s)
    _, _, names = _reference_tensors(env)
    joint_ids = robot.find_joints(list(names), preserve_order=True)[0]
    return target - robot.data.joint_pos.torch[:, joint_ids]


def reference_joint_tracking(
    env,
    asset_name: str = "robot",
    duration_s: float = REFERENCE_DURATION_S,
    sigma: float = 0.20,
) -> torch.Tensor:
    """Smooth whole-body tracking reward, normalized by joint count."""
    error = reference_joint_error_obs(env, asset_name, duration_s)
    return torch.exp(-torch.mean(torch.square(error), dim=1) / sigma)


def reference_torso_height_tracking(
    env,
    asset_name: str = "robot",
    body_name: str = "waist_yaw_link",
    duration_s: float = REFERENCE_DURATION_S,
    min_height: float = 0.08,
    target_height: float = 0.55,
    sigma: float = 0.10,
) -> torch.Tensor:
    """Track only the reference's normalized rise, rescaled to Asimov geometry."""
    robot = env.scene[asset_name]
    _, progress = _interpolated_reference(env, duration_s)
    body_id = robot.find_bodies(body_name)[0][0]
    measured = robot.data.body_link_pos_w.torch[:, body_id, 2] - env.scene.env_origins[:, 2]
    target = min_height + progress * (target_height - min_height)
    return torch.exp(-torch.square(measured - target) / (sigma * sigma))


def reference_torso_tilt_tracking(
    env,
    duration_s: float = REFERENCE_DURATION_S,
    sigma: float = 0.25,
) -> torch.Tensor:
    """Track global rise orientation without prescribing a turn direction or limb sequence.

    HumanUP publishes joint positions and head height, but not root orientation.  The missing channel is reconstructed
    as the weakest strategy-neutral contract: torso tilt should move smoothly from horizontal to vertical with the
    source trajectory's normalized height progress.  ``torso_tilt`` is directionless, so either side-roll and any
    valid hand/elbow contact order remain available to the policy.
    """
    _, progress = _interpolated_reference(env, duration_s)
    target = 0.5 * math.pi * (1.0 - progress)
    measured = torso_tilt(env)
    return torch.exp(-torch.square(measured - target) / (sigma * sigma))


def reset_reference_supine_state(env, env_ids: torch.Tensor | None, asset_name: str = "robot") -> None:
    """Reset to the retargeted reference's first pose, face-up and exactly snapped to flat ground."""
    robot = env.scene[asset_name]
    dev = env.device
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=dev)[slice(None) if env_ids is None else env_ids]
    elif not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
    if env_ids.numel() == 0:
        return

    target, _, names = _reference_tensors(env)
    joint_ids = robot.find_joints(list(names), preserve_order=True)[0]
    joint_pos = robot.data.default_joint_pos.torch[env_ids].clone()
    joint_pos[:, joint_ids] = target[0]
    joint_vel = torch.zeros_like(joint_pos)
    zeros = torch.zeros(env_ids.numel(), device=dev)
    root_quat = math_utils.quat_from_euler_xyz(zeros, torch.full_like(zeros, -0.5 * math.pi), zeros)
    root_vel = torch.zeros(env_ids.numel(), 6, device=dev)
    pos = env.scene.env_origins[env_ids].clone()
    pos[:, 2] += robot.data.default_root_state.torch[env_ids, 2]

    robot.write_root_pose_to_sim(torch.cat([pos, root_quat], dim=-1), env_ids=env_ids)
    robot.write_root_velocity_to_sim(root_vel, env_ids=env_ids)
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    robot.set_joint_position_target(joint_pos, env_ids=env_ids)
    robot.set_joint_velocity_target(joint_vel, env_ids=env_ids)

    terrain = _terrain_height(env)
    pos[:, 2] += ground_penetration(robot, env_ids, get_collision_spheres(robot), terrain)
    robot.write_root_pose_to_sim(torch.cat([pos, root_quat], dim=-1), env_ids=env_ids)

    set_limp_mask(env, env_ids, torch.zeros(env_ids.numel(), dtype=torch.bool, device=dev), asset_name=asset_name)
    state = get_state(env)
    state.category[env_ids] = CATEGORY_INDEX["supine"]
    state.control_start_step[env_ids] = 0
    state.policy_active[env_ids] = True


__all__ = [
    "REFERENCE_DURATION_S",
    "REFERENCE_PATH",
    "load_reference",
    "reference_joint_error_obs",
    "reference_joint_target",
    "reference_joint_tracking",
    "reference_phase",
    "reference_torso_height_tracking",
    "reference_torso_tilt_tracking",
    "reset_reference_supine_state",
]
