#!/usr/bin/env python3
# Copyright (c) 2026, Menlo Research.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Retarget HumanUP's published G1 get-up trajectory into Asimov-1 joint space.

HumanUP publishes Torch-pickled tensors rather than a robot-agnostic motion
file.  This builder extracts the raw float storage without importing Torch,
maps the 21 common joints by physical axis, leaves Asimov's wrists neutral,
and gradually corrects the endpoint to Asimov's own stable standing pose.
The result is a tracking reference, not an open-loop command trajectory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickletools
from pathlib import Path

import numpy as np

from sim2sim import constants as C


SOURCE_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint",
)

SOURCE_AXIS = {
    **{name: (0, 1, 0) for name in ("left_hip_pitch_joint", "left_knee_joint", "left_ankle_pitch_joint",
        "right_hip_pitch_joint", "right_knee_joint", "right_ankle_pitch_joint", "left_shoulder_pitch_joint",
        "left_elbow_joint", "right_shoulder_pitch_joint", "right_elbow_joint")},
    **{name: (1, 0, 0) for name in ("left_hip_roll_joint", "left_ankle_roll_joint", "right_hip_roll_joint",
        "right_ankle_roll_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint")},
    **{name: (0, 0, 1) for name in ("left_hip_yaw_joint", "right_hip_yaw_joint", "waist_yaw_joint",
        "left_shoulder_yaw_joint", "right_shoulder_yaw_joint")},
}

TARGET_AXIS = {
    "left_hip_pitch_joint": (0, 1, 0), "left_hip_roll_joint": (1, 0, 0), "left_hip_yaw_joint": (0, 0, -1),
    "left_knee_joint": (0, 1, 0), "left_ankle_pitch_joint": (0, 1, 0), "left_ankle_roll_joint": (-1, 0, 0),
    "right_hip_pitch_joint": (0, -1, 0), "right_hip_roll_joint": (1, 0, 0), "right_hip_yaw_joint": (0, 0, -1),
    "right_knee_joint": (0, -1, 0), "right_ankle_pitch_joint": (0, -1, 0), "right_ankle_roll_joint": (-1, 0, 0),
    "waist_yaw_joint": (0, 0, 1), "right_shoulder_pitch_joint": (0, -1, 0),
    "right_shoulder_roll_joint": (-1, 0, 0), "right_shoulder_yaw_joint": (0, 0, -1),
    "right_elbow_joint": (0, 1, 0), "left_shoulder_pitch_joint": (0, 1, 0),
    "left_shoulder_roll_joint": (-1, 0, 0), "left_shoulder_yaw_joint": (0, 0, -1),
    "left_elbow_joint": (0, -1, 0),
}

SOURCE_LIMITS = {
    "left_hip_pitch_joint": (-2.5307, 2.8798), "left_hip_roll_joint": (-0.5236, 2.9671),
    "left_hip_yaw_joint": (-2.7576, 2.7576), "left_knee_joint": (-0.087267, 2.8798),
    "left_ankle_pitch_joint": (-0.87267, 0.5236), "left_ankle_roll_joint": (-0.2618, 0.2618),
    "right_hip_pitch_joint": (-2.5307, 2.8798), "right_hip_roll_joint": (-2.9671, 0.5236),
    "right_hip_yaw_joint": (-2.7576, 2.7576), "right_knee_joint": (-0.087267, 2.8798),
    "right_ankle_pitch_joint": (-0.87267, 0.5236), "right_ankle_roll_joint": (-0.2618, 0.2618),
    "waist_yaw_joint": (-2.618, 2.618), "left_shoulder_pitch_joint": (-3.0892, 2.6704),
    "left_shoulder_roll_joint": (-1.5882, 2.2515), "left_shoulder_yaw_joint": (-2.618, 2.618),
    "left_elbow_joint": (-1.0472, 2.0944), "right_shoulder_pitch_joint": (-3.0892, 2.6704),
    "right_shoulder_roll_joint": (-2.2515, 1.5882), "right_shoulder_yaw_joint": (-2.618, 2.618),
    "right_elbow_joint": (-1.0472, 2.0944),
}

TARGET_LIMITS = {
    "left_hip_pitch_joint": (-1.57, 1.57), "left_hip_roll_joint": (-0.785398, 0.785398),
    "left_hip_yaw_joint": (-0.785398, 0.785398), "left_knee_joint": (0.0, 1.5),
    "left_ankle_pitch_joint": (-0.35, 0.35), "left_ankle_roll_joint": (-0.1, 0.1),
    "right_hip_pitch_joint": (-1.57, 1.57), "right_hip_roll_joint": (-0.785398, 0.785398),
    "right_hip_yaw_joint": (-0.785398, 0.785398), "right_knee_joint": (-1.5, 0.0),
    "right_ankle_pitch_joint": (-0.35, 0.35), "right_ankle_roll_joint": (-0.1, 0.1),
    "waist_yaw_joint": (-1.570796, 1.570796), "right_shoulder_pitch_joint": (-0.872665, 3.141593),
    "right_shoulder_roll_joint": (0.0, 1.570796), "right_shoulder_yaw_joint": (-1.570796, 1.570796),
    "right_elbow_joint": (-2.0944, 0.0), "left_shoulder_pitch_joint": (-3.141593, 0.872665),
    "left_shoulder_roll_joint": (-1.570796, 0.0), "left_shoulder_yaw_joint": (-1.570796, 1.570796),
    "left_elbow_joint": (0.0, 2.0944), "right_wrist_yaw_joint": (-3.141593, 3.141593),
    "left_wrist_yaw_joint": (-3.141593, 3.141593),
}


def _torch_float_storage(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    """Extract the single float32 storage from a Torch tensor pickle."""
    blobs = [arg for op, arg, _ in pickletools.genops(path.read_bytes()) if op.name == "BINBYTES"]
    storage = max(blobs, key=len)
    byte_count = int(np.prod(shape)) * np.dtype("<f4").itemsize
    return np.frombuffer(storage[-byte_count:], dtype="<f4").reshape(shape).copy()


def _map_joint(name: str, values: np.ndarray) -> np.ndarray:
    sign = float(np.sign(np.dot(SOURCE_AXIS[name], TARGET_AXIS[name])))
    values = sign * values
    src_lo, src_hi = SOURCE_LIMITS[name]
    if sign < 0:
        src_lo, src_hi = -src_hi, -src_lo
    dst_lo, dst_hi = TARGET_LIMITS[name]
    scale = np.where(values >= 0.0, dst_hi / src_hi, dst_lo / src_lo)
    return np.clip(values * scale, dst_lo, dst_hi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dof-pos", type=Path, required=True)
    parser.add_argument("--head-height", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_q = _torch_float_storage(args.dof_pos, (58, 23))
    source_head = _torch_float_storage(args.head_height, (58,))
    source_index = {name: i for i, name in enumerate(SOURCE_JOINT_NAMES)}
    target_q = np.zeros((source_q.shape[0], len(C.ASIMOV_1_JOINT_NAMES)), dtype=np.float32)
    for target_index, name in enumerate(C.ASIMOV_1_JOINT_NAMES):
        if name in source_index:
            target_q[:, target_index] = _map_joint(name, source_q[:, source_index[name]])

    # A retargeted reference must end in a pose that Asimov itself can hold.  Blend only the endpoint correction;
    # the source trajectory's nonlinear contact-rich middle remains intact for the tracking policy to adapt.
    standing = C.standing_init_joint_pos().astype(np.float32)
    phase = np.linspace(0.0, 1.0, source_q.shape[0], dtype=np.float32)
    target_q += phase[:, None] * (standing - target_q[-1])
    head_progress = np.clip((source_head - source_head[0]) / (source_head[-1] - source_head[0]), 0.0, 1.0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        joint_pos=target_q,
        height_progress=head_progress.astype(np.float32),
        joint_names=np.asarray(C.ASIMOV_1_JOINT_NAMES),
        source_joint_names=np.asarray(SOURCE_JOINT_NAMES),
    )
    receipt = {
        "schema_version": 1,
        "source": "HumanUP published getup_traj",
        "source_repository": "https://github.com/RunpeiDong/HumanUP",
        "source_folder": "https://drive.google.com/drive/folders/16Qcuz8Uv4e_1D0TnxqUs4OfCESKkwZtO",
        "source_dof_pos_sha256": hashlib.sha256(args.dof_pos.read_bytes()).hexdigest(),
        "source_head_height_sha256": hashlib.sha256(args.head_height.read_bytes()).hexdigest(),
        "frames": int(target_q.shape[0]),
        "target_joint_names": list(C.ASIMOV_1_JOINT_NAMES),
        "mapped_common_joints": [name for name in C.ASIMOV_1_JOINT_NAMES if name in source_index],
        "neutral_target_only_joints": [name for name in C.ASIMOV_1_JOINT_NAMES if name not in source_index],
        "omitted_source_only_joints": [name for name in SOURCE_JOINT_NAMES if name not in C.ASIMOV_1_JOINT_NAMES],
        "endpoint": "Asimov-1 default standing joint pose",
        "note": "Tracking reference only; zero-assist physical replay is the acceptance gate.",
    }
    args.output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
