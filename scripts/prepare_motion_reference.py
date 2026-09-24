"""Prepare an ankle-safe, left/right-balanced AMP reference from a source NPZ."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


JOINT_KEYS = ("joint_pos", "joint_vel", "dof_pos")
BODY_POLAR_KEYS = ("body_pos_w", "body_lin_vel_w", "local_body_pos")
BODY_AXIAL_KEYS = ("body_ang_vel_w",)
BODY_QUAT_KEYS = ("body_quat_w",)


def _mirror_indices(names: np.ndarray) -> np.ndarray:
    strings = [str(name) for name in names]
    indices = {name: index for index, name in enumerate(strings)}
    mirrored = []
    for name in strings:
        if name.startswith("left_"):
            counterpart = "right_" + name[5:]
        elif name.startswith("right_"):
            counterpart = "left_" + name[6:]
        else:
            counterpart = name
        if counterpart not in indices:
            raise ValueError(f"Missing mirrored counterpart for {name}: {counterpart}")
        mirrored.append(indices[counterpart])
    return np.asarray(mirrored)


def repair_ankle_motion(
    data: dict[str, np.ndarray], max_abs_roll: float = 0.08, max_abs_pitch: float = 0.34
) -> dict[str, np.ndarray]:
    """Scale paired ankle trajectories below their URDF limits, preserving velocities."""
    result = {key: value.copy() for key, value in data.items()}
    names = [str(name) for name in result["joint_names"]]
    for joint, limit in (("ankle_roll_joint", max_abs_roll), ("ankle_pitch_joint", max_abs_pitch)):
        if limit <= 0:
            raise ValueError(f"Expected positive bound for {joint}")
        ankle_ids = [names.index(f"{side}_{joint}") for side in ("left", "right")]
        peak = float(np.max(np.abs(result["joint_pos"][:, ankle_ids])))
        scale = min(1.0, limit / peak) if peak else 1.0
        for key in JOINT_KEYS:
            if key in result:
                result[key][:, ankle_ids] *= scale
    return result


def mirror_reference(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Reflect a motion across the sagittal plane and exchange left/right links."""
    if str(data["body_quat_w_format"].item()) != "wxyz":
        raise ValueError("Expected wxyz body quaternions")
    joint_names = [str(name) for name in data["joint_names"]]
    if any(not (name.startswith(("left_", "right_")) or name == "waist_yaw_joint") for name in joint_names):
        raise ValueError("Joint mirror signs need review for an unrecognized central joint")

    result = {key: value.copy() for key, value in data.items()}
    joint_indices = _mirror_indices(data["joint_names"])
    body_indices = _mirror_indices(data["body_names"])

    # The paired URDF joint axes and waist yaw all reverse sign under y reflection.
    for key in JOINT_KEYS:
        if key in data:
            result[key] = -data[key][:, joint_indices].copy()

    for key in BODY_POLAR_KEYS:
        if key in data:
            result[key] = data[key][:, body_indices].copy()
            result[key][..., 1] *= -1
    for key in BODY_AXIAL_KEYS:
        if key in data:
            result[key] = data[key][:, body_indices].copy()
            result[key][..., (0, 2)] *= -1
    for key in BODY_QUAT_KEYS:
        if key in data:
            result[key] = data[key][:, body_indices].copy()
            result[key][..., (1, 3)] *= -1

    if "root_pos" in data:
        result["root_pos"][..., 1] *= -1
    if "root_rot" in data:
        result["root_rot"][..., (1, 3)] *= -1
    return result


def prepare(source: Path, destination: Path, max_abs_roll: float = 0.08) -> tuple[Path, Path]:
    with np.load(source, allow_pickle=False) as archive:
        source_data = {key: archive[key] for key in archive.files}
    repaired = repair_ankle_motion(source_data, max_abs_roll)
    mirrored = mirror_reference(repaired)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mirror_destination = destination.with_name(destination.stem + "_mirrored.npz")
    np.savez_compressed(destination, **repaired)
    np.savez_compressed(mirror_destination, **mirrored)
    return destination, mirror_destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--ankle-roll-max", type=float, default=0.08)
    args = parser.parse_args()
    for output in prepare(args.source, args.destination, args.ankle_roll_max):
        print(output)
