# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Asimov-1 configurations.

The robot's hardware parameters come from the robot model only (see :mod:`cyclotron.hardware_model`): joint limits from
the urdf, armature and friction from its ``motors.yaml``, the spawn height from its kinematics. This module holds the
controller the policy is trained for (actuator groups, PD gains, delays) and training choices (default pose, action
scale), and no hardware parameter.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from cyclotron import hardware_model

from .asimov_1_ankle_actuator import ParallelAnkleActuatorCfg

ASIMOV_1_URDF_PATH = hardware_model.urdf_path()


DELAY_MIN_LAG = 0
DELAY_MAX_LAG = 5
ASIMOV_1_ACTION_SCALE = 0.25
# The links whose collision geometry touches the ground when the robot stands.
ASIMOV_1_FOOT_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link")
# How far above the ground the soles are when the robot spawns at its default pose (m).
ASIMOV_1_SPAWN_CLEARANCE = 0.025


ASIMOV_1_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
]
"""The joints the policy drives, in its action order. The neck is held at its default pose."""


def _delayed_pd(joint_names_expr: list[str], stiffness, damping) -> DelayedPDActuatorCfg:
    """A delayed PD group. Its armature and friction are filled in from motors.yaml, and its limits are the urdf's."""
    return DelayedPDActuatorCfg(
        joint_names_expr=joint_names_expr,
        stiffness=stiffness,
        damping=damping,
        min_delay=DELAY_MIN_LAG,
        max_delay=DELAY_MAX_LAG,
    )


ASIMOV_1_ACTUATORS = {
    "hip_pitch": _delayed_pd([".*_hip_pitch_joint"], stiffness=150.0, damping=5.0),
    "hip_roll": _delayed_pd([".*_hip_roll_joint"], stiffness=150.0, damping=5.0),
    "hip_yaw": _delayed_pd([".*_hip_yaw_joint"], stiffness=150.0, damping=5.0),
    "knee": _delayed_pd([".*_knee_joint"], stiffness=150.0, damping=5.0),
    "ankle_pitch": _delayed_pd([".*_ankle_pitch_joint"], stiffness=224.42, damping=10.201),
    "ankle_roll": _delayed_pd([".*_ankle_roll_joint"], stiffness=35.20, damping=1.600),
    "waist": _delayed_pd(["waist_yaw_joint"], stiffness=65.0, damping=5.0),
    "shoulder_pitch": _delayed_pd([".*_shoulder_pitch_joint"], stiffness=57.0, damping=5.0),
    "shoulder_roll": _delayed_pd([".*_shoulder_roll_joint"], stiffness=86.0, damping=5.0),
    "shoulder_yaw": _delayed_pd([".*_shoulder_yaw_joint"], stiffness=96.0, damping=5.0),
    "elbow_wrist": _delayed_pd([".*_elbow_joint", ".*_wrist_yaw_joint"], stiffness=40.0, damping=2.0),
    # Not driven by the policy: holds the head at its default pose. The gains of the elbow and wrist, which have the
    # same motor.
    "neck": _delayed_pd(["neck_yaw_joint", "neck_pitch_joint"], stiffness=40.0, damping=2.0),
}

# The PD gains of each ankle motor in the firmware.
ASIMOV_1_ANKLE_MOTOR_KP = 27.5
ASIMOV_1_ANKLE_MOTOR_KD = 1.25

ASIMOV_1_PARALLEL_ANKLE_ACTUATORS = {
    **{name: cfg for name, cfg in ASIMOV_1_ACTUATORS.items() if name not in ("ankle_pitch", "ankle_roll")},
    "ankle": ParallelAnkleActuatorCfg(
        joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
        stiffness=ASIMOV_1_ANKLE_MOTOR_KP,
        damping=ASIMOV_1_ANKLE_MOTOR_KD,
        min_delay=DELAY_MIN_LAG,
        max_delay=DELAY_MAX_LAG,
    ),
}


ASIMOV_1_STANDING_INIT_STATE = ArticulationCfg.InitialStateCfg(
    # The height is the robot model's (apply_hardware_model).
    pos=(0.0, 0.0, 0.0),
    joint_pos={
        "left_hip_pitch_joint": -0.15,
        "right_hip_pitch_joint": 0.15,
        ".*_hip_roll_joint": 0.0,
        ".*_hip_yaw_joint": 0.0,
        "left_knee_joint": 0.45,
        "right_knee_joint": -0.45,
        "left_ankle_pitch_joint": -0.30,
        "right_ankle_pitch_joint": 0.30,
        ".*_ankle_roll_joint": 0.0,
        "waist_yaw_joint": 0.0,
        "left_shoulder_pitch_joint": -0.25,
        "right_shoulder_pitch_joint": 0.25,
        "left_shoulder_roll_joint": -0.05,
        "right_shoulder_roll_joint": 0.05,
        ".*_shoulder_yaw_joint": 0.0,
        # In the urdf's convention, whose elbow zero is the forearm pointing forward (straight arm: left -1.4836,
        # right +1.4836): the arms nearly straight, 0.4 rad bent.
        "left_elbow_joint": -1.0836,
        "right_elbow_joint": 1.0836,
        ".*_wrist_yaw_joint": 0.0,
        "neck_.*_joint": 0.0,
    },
    joint_vel={".*": 0.0},
)


def apply_hardware_model(robot: ArticulationCfg) -> ArticulationCfg:
    """Fill ``robot``'s hardware parameters in from the robot model its urdf (``spawn.asset_path``) belongs to: the
    actuator groups' armature and friction from ``motors.yaml``, and the spawn height. Run it again after changing the
    urdf (a Hydra override, or the run's own model at ``--play`` and ``--export``)."""
    hardware_model.apply(robot, foot_links=ASIMOV_1_FOOT_LINKS, spawn_clearance=ASIMOV_1_SPAWN_CLEARANCE)
    return robot


ASIMOV_1_DELAYED_CFG = apply_hardware_model(
    ArticulationCfg(
        spawn=sim_utils.UrdfFileCfg(
            asset_path=ASIMOV_1_URDF_PATH,
            fix_base=False,
            merge_fixed_joints=True,
            joint_drive=sim_utils.UrdfFileCfg.JointDriveCfg(
                target_type="position",
                gains=sim_utils.UrdfFileCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
            ),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ASIMOV_1_STANDING_INIT_STATE,
        soft_joint_pos_limit_factor=0.9,
        actuators=ASIMOV_1_ACTUATORS,
    )
)

ASIMOV_1_PARALLEL_ANKLE_CFG = apply_hardware_model(
    ASIMOV_1_DELAYED_CFG.replace(actuators=ASIMOV_1_PARALLEL_ANKLE_ACTUATORS)
)
