#!/usr/bin/env python3
"""Evaluate the pinned OpenHorizon Asimov get-up policy on a Cyclotron cache export.

The cache input is a plain NPZ containing ``root_height``, ``root_quat``, ``joint_pos``, ``joint_vel``, ``episode_id``
and ``joint_names``.  The script deliberately uses the upstream standalone MuJoCo runner and motor model.  A rollout
passes only after satisfying Cyclotron's stricter feet-only stable-standing gate for one continuous second.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import mujoco
import numpy as np

PINNED_POLICY_SHA256 = "aa43dfcbae7bdee333c97202b6159642c4c6ad0612ba85b853a7952d6ef6c717"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_upstream_runner(policy_root: Path):
    module_spec = importlib.util.spec_from_file_location("openhorizon_runner", policy_root / "run_policy_mujoco.py")
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"cannot import the OpenHorizon runner from {policy_root}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mjcf", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()

    policy_path = args.policy_root / "policies" / "getup.onnx"
    spec_path = args.policy_root / "policies" / "getup_policy_spec.json"
    policy_hash = sha256(policy_path)
    if policy_hash != PINNED_POLICY_SHA256:
        raise RuntimeError(f"unexpected OpenHorizon policy hash: {policy_hash}")

    upstream = load_upstream_runner(args.policy_root)
    policy_spec = json.loads(spec_path.read_text())
    model = upstream.build_model(str(args.mjcf), policy_spec["physics_dt"])
    data = mujoco.MjData(model)
    policy = upstream.Policy(str(policy_path), policy_spec, model)
    cache = np.load(args.cache, allow_pickle=False)
    cache_names = tuple(str(name) for name in cache["joint_names"].tolist())
    cache_indices = np.array([cache_names.index(name) for name in policy.names])

    torso_id = model.body("waist_yaw_link").id
    ankle_ids = {
        model.body("left_ankle_roll_link").id,
        model.body("right_ankle_roll_link").id,
    }
    ground_id = model.geom("ground").id
    decimation = round(1.0 / policy_spec["rate_hz"] / model.opt.timestep)
    policy_step_s = model.opt.timestep * decimation

    def both_feet_contact() -> bool:
        contacted: set[int] = set()
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            if contact.geom1 == ground_id:
                other_geom = contact.geom2
            elif contact.geom2 == ground_id:
                other_geom = contact.geom1
            else:
                continue
            body_id = int(model.geom_bodyid[other_geom])
            if body_id in ankle_ids:
                contacted.add(body_id)
        return contacted == ankle_ids

    def reset(cache_index: int) -> None:
        mujoco.mj_resetData(model, data)
        policy.reset()
        data.qpos[:3] = (0.0, 0.0, float(cache["root_height"][cache_index]))
        data.qpos[3:7] = cache["root_quat"][cache_index]
        data.qpos[policy.qadr] = cache["joint_pos"][cache_index, cache_indices]
        data.qvel[:] = 0.0
        data.qvel[policy.vadr] = cache["joint_vel"][cache_index, cache_indices]
        mujoco.mj_forward(model, data)

    def run(cache_index: int, record: bool = False) -> dict:
        reset(cache_index)
        hold_s = 0.0
        first_gate_s = None
        peak_height = 0.0
        minimum_tilt = math.pi
        peak_speed = 0.0
        frames: list[tuple] = []
        recorder = upstream.Recorder(model, str(args.video)) if record and args.video else None
        try:
            for step in range(round(15.0 / policy_step_s)):
                policy.step(data)
                upstream._physics(model, data, policy, decimation, None, recorder)
                upright_cosine = float(data.xmat[torso_id].reshape(3, 3)[2, 2])
                torso_tilt = math.acos(max(-1.0, min(1.0, upright_cosine)))
                pelvis_height = float(data.xpos[policy.pelvis][2])
                root_speed = float(np.linalg.norm(data.qvel[:3]))
                feet = both_feet_contact()
                stable = pelvis_height >= 0.491 and torso_tilt <= 0.35 and feet and root_speed < 0.3
                hold_s = hold_s + policy_step_s if stable else 0.0
                if stable and first_gate_s is None:
                    first_gate_s = (step + 1) * policy_step_s
                peak_height = max(peak_height, pelvis_height)
                minimum_tilt = min(minimum_tilt, torso_tilt)
                peak_speed = max(peak_speed, root_speed)
                if record:
                    frames.append(
                        (
                            step + 1,
                            data.qpos.copy(),
                            data.qvel.copy(),
                            policy.last.copy(),
                            pelvis_height,
                            torso_tilt,
                            root_speed,
                            feet,
                            hold_s,
                        )
                    )
                if hold_s >= 1.0:
                    break
        finally:
            if recorder is not None:
                recorder.close()

        result = {
            "cache_index": cache_index,
            "episode_id": int(cache["episode_id"][cache_index]),
            "success": hold_s >= 1.0,
            "time_to_gate_s": first_gate_s,
            "time_to_success_s": (step + 1) * policy_step_s if hold_s >= 1.0 else None,
            "pelvis_height_peak_m": peak_height,
            "torso_tilt_min_rad": minimum_tilt,
            "peak_root_speed_m_s": peak_speed,
            "final_hold_s": hold_s,
        }
        if record:
            np.savez_compressed(
                args.output_dir / "heldout-success-trajectory.npz",
                step=np.array([frame[0] for frame in frames]),
                qpos=np.stack([frame[1] for frame in frames]),
                qvel=np.stack([frame[2] for frame in frames]),
                action=np.stack([frame[3] for frame in frames]),
                pelvis_height=np.array([frame[4] for frame in frames]),
                torso_tilt=np.array([frame[5] for frame in frames]),
                root_speed=np.array([frame[6] for frame in frames]),
                both_feet=np.array([frame[7] for frame in frames]),
                hold=np.array([frame[8] for frame in frames]),
            )
        return result

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = [run(cache_index) for cache_index in range(len(cache["root_height"]))]
    first_success = next((result for result in results if result["success"]), None)
    if first_success is not None:
        run(first_success["cache_index"], record=True)
    success_count = sum(result["success"] for result in results)
    summary = {
        "schema_version": 1,
        "policy_sha256": policy_hash,
        "cache_sha256": sha256(args.cache),
        "pose_count": len(results),
        "success_count": success_count,
        "success_rate": success_count / len(results),
        "acceptance": {
            "pelvis_height_m": 0.491,
            "torso_tilt_rad": 0.35,
            "both_ankles_contact": True,
            "root_speed_m_s": 0.3,
            "hold_s": 1.0,
        },
        "first_success": first_success,
        "per_pose": results,
    }
    (args.output_dir / "heldout-supine-validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
