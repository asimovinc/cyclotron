# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""The lower-body policy: the Asimov-1 velocity tasks with ``env.lower_body_policy=true``.

The policy drives the 12 leg joints. Everything else the robot model actuates (the waist, both arms and the neck) is
driven by sampled motion while training, which the legs must balance against, and held at the default pose by its
actuators in the play tasks. The robot's IMU is on the torso, above the waist yaw joint, so the policy observes the
waist yaw joint, though it doesn't control it:

* actions: the 12 leg joints, with the full-body task's scales and clipping;
* actor: IMU, command, the leg joints and the waist yaw joint (positions and velocities), the last action;
* critic: the full-body critic, plus the joints neither policy drives (the neck);
* AMP: the leg joints only, so the discriminator compares leg motion with the reference;
* pose rewards: the leg joints only, so the sampled upper body isn't penalized.

Adapted from the 2026-10-26 lower-body run (``repro/lower-body-27dof-2026-10-26``), on the hardware repo's robot model:
no grippers or wrist pitch joints, and the elbow angles in its urdf's convention.
"""

from __future__ import annotations

import re

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg

from cyclotron import hardware_model
from cyclotron.assets.robots.asimov_1 import ASIMOV_1_ACTION_SCALE, ASIMOV_1_JOINT_NAMES

from . import mdp

LEG_JOINT_NAMES = tuple(ASIMOV_1_JOINT_NAMES[:12])
WAIST_JOINT_NAME = "waist_yaw_joint"
# The joints the actor observes: the legs it drives, and the waist under its IMU.
OBSERVED_JOINT_NAMES = LEG_JOINT_NAMES + (WAIST_JOINT_NAME,)

# The sampled upper-body motion (the 2026-10-26 run's settings). Joints a preset leaves out take their default pose
# plus jitter. Preset angles are in the hardware urdf's convention; its elbows' zero is the forearm pointing forward
# (straight arm: left -1.48, right +1.48), and the 2026-10-26 run's urdf had the opposite elbow sign.
UPPER_BODY_MOTION_CONFIG = {
    "sampling_weights": (0.5, 0.2, 0.2, 0.1),  # independent / mirrored / preset / neutral
    "transition_time_range_s": (1.0, 3.0),
    "hold_time_range_s": (1.0, 6.0),
    "max_joint_speed": 2.0,  # rad/s; long moves extend the sampled transition time
    "limit_margin": 0.02,  # rad inside the articulation's soft limits
    "waist_yaw_range": (-0.5, 0.5),
    "pose_jitter": 0.1,
    "neutral_range": ASIMOV_1_ACTION_SCALE,
    "pose_presets": (
        # Arms raised forward, elbows straight, turned inward.
        {
            "right_shoulder_pitch_joint": 1.4,
            "left_shoulder_pitch_joint": -1.4,
            "right_shoulder_roll_joint": 0.15,
            "left_shoulder_roll_joint": -0.15,
            "right_shoulder_yaw_joint": -1.35,
            "left_shoulder_yaw_joint": 1.35,
            "right_elbow_joint": 1.48,
            "left_elbow_joint": -1.48,
        },
        # Forward reach.
        {
            "right_shoulder_pitch_joint": 1.4,
            "left_shoulder_pitch_joint": -1.4,
            "right_shoulder_roll_joint": 0.15,
            "left_shoulder_roll_joint": -0.15,
            "right_elbow_joint": 0.3,
            "left_elbow_joint": -0.3,
        },
        # Overhead reach.
        {
            "right_shoulder_pitch_joint": 2.7,
            "left_shoulder_pitch_joint": -2.7,
            "right_shoulder_roll_joint": 0.2,
            "left_shoulder_roll_joint": -0.2,
            "right_elbow_joint": 0.4,
            "left_elbow_joint": -0.4,
        },
        # Arms spread sideways.
        {
            "right_shoulder_roll_joint": 1.3,
            "left_shoulder_roll_joint": -1.3,
            "right_elbow_joint": 0.5,
            "left_elbow_joint": -0.5,
        },
    ),
}


def _joints_cfg(names) -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=list(names), preserve_order=True)


def _only(values: dict, names) -> dict:
    """The entries of a ``{regex or joint name: value}`` dict that apply to one of ``names``."""
    return {key: value for key, value in values.items() if any(re.fullmatch(key, name) for name in names)}


def upper_body_joint_names(urdf: str) -> list[str]:
    """Every joint the robot model actuates that the lower-body policy doesn't drive, in the urdf's order."""
    return [
        name
        for name, joint in hardware_model.load_urdf_joints(urdf).items()
        if joint.actuated and name not in LEG_JOINT_NAMES
    ]


def configure_lower_body(env_cfg, sample_upper_body_motion: bool) -> None:
    """Turn a full-body Asimov-1 velocity task config into the lower-body one (see the module docstring). Running it
    again changes nothing."""
    urdf = env_cfg.scene.robot.spawn.asset_path
    upper_body = upper_body_joint_names(urdf)
    held = [name for name in upper_body if name not in ASIMOV_1_JOINT_NAMES]

    action = env_cfg.actions.joint_pos
    action.joint_names = list(LEG_JOINT_NAMES)
    for field in ("scale", "offset", "clip"):
        values = getattr(action, field)
        if isinstance(values, dict):
            setattr(action, field, _only(values, LEG_JOINT_NAMES))

    # Actor: the joint observations keep their slots, with only the legs and the waist yaw joint.
    policy = env_cfg.observations.policy
    for quantity in ("joint_pos", "joint_vel"):
        for slot in ("01", "23", "45"):
            term = getattr(policy, f"{quantity}_slot{slot}")
            names = term.params["asset_cfg"].joint_names
            term.params["asset_cfg"] = _joints_cfg(name for name in names if name in OBSERVED_JOINT_NAMES)

    # Privileged critic: also the joints outside the full-body policy's (the neck), which the sampler moves.
    critic = env_cfg.observations.critic
    if held:
        critic.joint_pos_held = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": _joints_cfg(held)})
        critic.joint_vel_held = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": _joints_cfg(held)})

    amp = getattr(env_cfg.observations, "amp", None)
    if amp is not None:
        amp.joint_pos.params["asset_cfg"] = _joints_cfg(LEG_JOINT_NAMES)
        amp.joint_vel.params["asset_cfg"] = _joints_cfg(LEG_JOINT_NAMES)

    pose = env_cfg.rewards.pose.params
    pose["asset_cfg"] = _joints_cfg(LEG_JOINT_NAMES)
    for key in ("std_standing", "std_walking", "std_running"):
        pose[key] = _only(pose[key], LEG_JOINT_NAMES)
    env_cfg.rewards.joint_deviation_l1.params["asset_cfg"] = _joints_cfg(LEG_JOINT_NAMES)

    env_cfg.events.upper_body_motion = (
        EventTerm(
            func=mdp.randomize_upper_body_motion,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            params={"asset_cfg": _joints_cfg(upper_body), "motion_config": UPPER_BODY_MOTION_CONFIG},
        )
        if sample_upper_body_motion
        else None
    )
