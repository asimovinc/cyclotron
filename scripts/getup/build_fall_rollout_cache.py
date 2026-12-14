# Copyright (c) 2026, Menlo Research.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Collect recovery starts from real walking-policy falls.

The collector runs a released Cyclotron walking policy on the get-up task's
collision asset, varies velocity commands and disturbance time, then applies
one of three explicit failures:

``push``
    Escalating horizontal velocity kicks while the walking policy remains in
    control.  Actuators become limp only after the robot is already falling.
``policy_loss``
    The controller disappears at a random gait phase and the robot enters the
    configured limp shutdown mode.
``push_policy_loss``
    A horizontal kick and controller loss happen together.

Every fall is retained in an episode archive.  Only finite, penetration-free,
settled states in one of the six recovery categories become reset-cache rows.
The train/held-out split is assigned by complete episode before pose
deduplication, so one fall can never leak frames into both sides.

Example::

    python scripts/getup/build_fall_rollout_cache.py --headless \
        --checkpoint ~/models/asimov1-locomotion-0818.onnx \
        --num_envs 32 --target_states 256 \
        --output_dir ~/getup_cache/walking_falls_v0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

from isaaclab.app import launch_simulation
from isaaclab_rl.entrypoints.common import close_env, create_isaaclab_env, set_hydra_args
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import cyclotron.tasks  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rsl_rl"))
import cli_args  # isort: skip
import _common as gc  # isort: skip
from fall_rollout_dataset import (  # isort: skip
    ARCHIVE_FORMAT_VERSION,
    build_fallen_cache,
    deduplicate_settled,
    episode_split,
    save_torch_atomic,
)
from walking_policy import load_plain_onnx_mlp  # isort: skip

parser = argparse.ArgumentParser(description="Build get-up reset caches from walking-policy-induced falls.")
parser.add_argument("--task", default="Asimov1-Velocity-AMP-Play-v0")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--checkpoint", required=True, help="Full path to a 78-input, 23-action walking policy ONNX.")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--target_states", type=int, default=256, help="Unique settled poses across both splits.")
parser.add_argument("--max_rounds", type=int, default=100)
parser.add_argument("--max_minutes", type=float, default=13.0)
parser.add_argument("--warmup_s_min", type=float, default=1.0)
parser.add_argument("--warmup_s_max", type=float, default=4.0)
parser.add_argument("--round_timeout_s", type=float, default=10.0)
parser.add_argument("--settle_min_s", type=float, default=0.75)
parser.add_argument("--snapshot_times_s", default="0.0,0.1,0.2,0.4,0.8")
parser.add_argument("--heldout_fraction", type=float, default=0.2)
parser.add_argument("--push_base_mps", type=float, default=0.5)
parser.add_argument("--push_increment_mps", type=float, default=0.5)
parser.add_argument("--push_interval_s", type=float, default=0.5)
parser.add_argument("--max_pushes", type=int, default=5)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--audit_archive", default=None, help="Existing fall-episodes.pt used to verify a visual rerun.")
parser.add_argument(
    "--audit_episode_ids",
    default="",
    help="Comma-separated first-round episode ids to render as provenance-checked clips.",
)
parser.add_argument("--audit_width", type=int, default=960)
parser.add_argument("--audit_height", type=int, default=540)
parser.add_argument("--audit_fps", type=int, default=10)
parser.add_argument("--audit_render_every_n_steps", type=int, default=5)
parser.add_argument("--audit_probe_only", action="store_true", help="Capture one frame per selected episode and exit.")
cli_args.add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
args_cli.headless = True
args_cli.frontend = "torch"
if args_cli.audit_episode_ids:
    args_cli.enable_cameras = True
    args_cli.require_kit = True
set_hydra_args(hydra_args)


DISTURBANCES = ("push", "policy_loss", "push_policy_loss")
COMMAND_FAMILIES = ("forward", "backward", "left", "right", "diagonal", "turn")

MAX_ROOT_SPEED = 0.05
MAX_ROOT_ANG_SPEED = 0.30
MAX_JOINT_SPEED = 1.0
MAX_PENETRATION = 0.01


def _tensor(value):
    """Read Isaac Lab 2 tensors and Isaac Lab 3 tensor views through one narrow boundary."""
    return getattr(value, "torch", value)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sample_commands(episode_ids, device):
    """Return commands and stable family ids, balanced across complete episodes."""
    import torch

    n = episode_ids.numel()
    family = episode_ids.remainder(len(COMMAND_FAMILIES))
    command = torch.zeros(n, 3, device=device)
    magnitude = torch.rand(n, device=device)

    rows = family == 0
    command[rows, 0] = 0.35 + 0.40 * magnitude[rows]
    rows = family == 1
    command[rows, 0] = -(0.20 + 0.25 * magnitude[rows])
    rows = family == 2
    command[rows, 1] = 0.20 + 0.25 * magnitude[rows]
    rows = family == 3
    command[rows, 1] = -(0.20 + 0.25 * magnitude[rows])
    rows = family == 4
    command[rows, 0] = 0.25 + 0.30 * magnitude[rows]
    command[rows, 1] = torch.where(episode_ids[rows].remainder(2) == 0, 0.30, -0.30)
    rows = family == 5
    command[rows, 2] = torch.where(episode_ids[rows].remainder(2) == 0, 0.55, -0.55)
    return command, family


def _root_tilt(root_quat):
    import torch

    import isaaclab.utils.math as math_utils

    up = torch.zeros(root_quat.shape[0], 3, device=root_quat.device)
    up[:, 2] = 1.0
    body_up = math_utils.quat_apply_inverse(root_quat, up)
    return torch.acos(body_up[:, 2].clamp(-1.0, 1.0))


def _snapshot_record(raw_env, robot, env_index: int, episode_id: int, disturbance_id: int, command, elapsed_s: float):
    root_pos = _tensor(robot.data.root_pos_w)[env_index] - raw_env.scene.env_origins[env_index]
    return {
        "episode_id": episode_id,
        "env_index": env_index,
        "disturbance_id": disturbance_id,
        "command": command.detach().cpu(),
        "elapsed_s": elapsed_s,
        "root_pos": root_pos.detach().cpu(),
        "root_quat": _tensor(robot.data.root_quat_w)[env_index].detach().cpu(),
        "root_lin_vel": _tensor(robot.data.root_lin_vel_w)[env_index].detach().cpu(),
        "root_ang_vel": _tensor(robot.data.root_ang_vel_w)[env_index].detach().cpu(),
        "joint_pos": _tensor(robot.data.joint_pos)[env_index].detach().cpu(),
        "joint_vel": _tensor(robot.data.joint_vel)[env_index].detach().cpu(),
    }


def _configure_collection(env_cfg) -> None:
    from cyclotron.assets.robots.asimov_1 import ASIMOV_1_GETUP_CFG

    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # The walking policy sees the same 23 joints, observations and action
    # scaling, but the resulting cache must match the get-up task's collision
    # shell exactly or reset loading correctly refuses it.
    env_cfg.scene.robot = ASIMOV_1_GETUP_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    audit_episode_ids = [int(value) for value in args_cli.audit_episode_ids.split(",") if value.strip()]
    if len(audit_episode_ids) == 1:
        from isaaclab.visualizers.visualizer_cfg import VisualizerCfg

        episode_id = audit_episode_ids[0]
        visualizer_cfg = env_cfg.sim.default_visualizer_cfg or VisualizerCfg()
        env_cfg.sim.default_visualizer_cfg = visualizer_cfg
        visualizer_cfg.origin_type = "asset"
        visualizer_cfg.origin_env_index = episode_id
        visualizer_cfg.origin_track_path = "robot"
        visualizer_cfg.eye = (3.2, -3.2, 1.0)
        visualizer_cfg.lookat = (0.0, 0.0, 0.5)
        visualizer_cfg.headless = True
    env_cfg.scene.terrain.terrain_type = "plane"
    env_cfg.scene.terrain.terrain_generator = None
    env_cfg.scene.terrain.max_init_terrain_level = None

    # The collector owns episode boundaries after the disturbance.  An RL
    # termination must not reset the robot at the first tilt and erase the fall
    # state we are trying to observe.
    env_cfg.episode_length_s = 1.0e6
    env_cfg.terminations.fell_over = None
    env_cfg.terminations.time_out = None

    # Commands are written directly every step.  Heading control and automatic
    # resampling would otherwise modify the intended command mid-episode.
    env_cfg.commands.twist.resampling_time_range = (1.0e9, 1.0e9)
    env_cfg.commands.twist.rel_standing_envs = 0.0
    env_cfg.commands.twist.rel_heading_envs = 0.0
    env_cfg.commands.twist.heading_command = False

    if args_cli.audit_episode_ids:
        env_cfg.viewer.resolution = (args_cli.audit_width, args_cli.audit_height)


def _load_audit_expectations(archive_path: str, episode_ids: list[int]) -> dict[int, dict]:
    """Load the exact episode and settled-state records that a visual rerun must reproduce."""
    import torch

    archive = torch.load(archive_path, map_location="cpu", weights_only=False)
    episode_by_id = {int(record["episode_id"]): record for record in archive["episodes"]}
    settled_by_id = {int(record["episode_id"]): record for record in archive["settled_records"]}

    expectations = {}
    for episode_id in episode_ids:
        if episode_id not in episode_by_id:
            raise ValueError(f"audit episode {episode_id} is absent from {archive_path}")
        if episode_id not in settled_by_id:
            raise ValueError(f"audit episode {episode_id} has no accepted settled state in {archive_path}")
        expectations[episode_id] = {
            "episode": episode_by_id[episode_id],
            "settled": settled_by_id[episode_id],
            "category": archive["categories"][int(settled_by_id[episode_id]["label"])],
        }
    return expectations


def _audit_filename(episode_id: int, expectation: dict) -> str:
    episode = expectation["episode"]
    return f"episode-{episode_id:03d}-{episode['command_family']}-{episode['disturbance']}-" f"{episode['split']}.mp4"


def _collect(env_cfg) -> dict:
    import cv2
    import numpy as np
    import torch

    from cyclotron.tasks.getup.mdp.limp import set_limp, set_limp_mask
    from cyclotron.tasks.getup.mdp.resets import (
        CACHED_CATEGORIES,
        GETUP_CATEGORIES,
        compute_label_inputs,
        get_collision_spheres,
        label_fallen_states,
    )

    checkpoint = os.path.abspath(os.path.expanduser(args_cli.checkpoint))
    output_dir = os.path.abspath(os.path.expanduser(args_cli.output_dir))
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(checkpoint)
    if not checkpoint.endswith(".onnx"):
        raise ValueError("the first recorder slice accepts the published plain-MLP ONNX policy")

    audit_episode_ids = [int(value) for value in args_cli.audit_episode_ids.split(",") if value.strip()]
    if len(audit_episode_ids) != len(set(audit_episode_ids)):
        raise ValueError("audit episode ids must be unique")
    if audit_episode_ids and not args_cli.audit_archive:
        raise ValueError("--audit_archive is required when --audit_episode_ids is set")
    if any(episode_id < 0 or episode_id >= args_cli.num_envs for episode_id in audit_episode_ids):
        raise ValueError("visual audit currently accepts only first-round episode ids")

    audit_expectations = (
        _load_audit_expectations(os.path.abspath(os.path.expanduser(args_cli.audit_archive)), audit_episode_ids)
        if audit_episode_ids
        else {}
    )
    env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
    raw_env = env.unwrapped
    robot = raw_env.scene["robot"]
    device = raw_env.device
    num_envs = raw_env.num_envs
    all_ids = torch.arange(num_envs, device=device)
    command_term = raw_env.command_manager.get_term("twist")
    policy = load_plain_onnx_mlp(checkpoint, device)
    spheres = get_collision_spheres(robot)
    torch.manual_seed(args_cli.seed)

    audit_trackers = {}
    audit_frame_dirs = {}
    audit_settled_images = {}
    audit_observed = {}
    audit_frame_count = {episode_id: 0 for episode_id in audit_episode_ids}
    audit_visualizer = None
    if audit_episode_ids:
        audit_visualizer = next(
            (visualizer for visualizer in raw_env.sim.visualizers if hasattr(visualizer, "render_rgb_array")),
            None,
        )
        if audit_visualizer is None:
            raise RuntimeError("visual audit requires the Kit visualizer; launch with --viz kit")

        audit_dir = os.path.join(output_dir, "audit-clips")
        os.makedirs(audit_dir, exist_ok=True)
        for episode_id in audit_episode_ids:
            name = _audit_filename(episode_id, audit_expectations[episode_id]).removesuffix(".mp4")
            frame_dir = os.path.join(audit_dir, name)
            os.makedirs(frame_dir, exist_ok=True)
            audit_frame_dirs[episode_id] = frame_dir
            audit_trackers[episode_id] = gc.SmoothedTracker(alpha=0.15)

    def capture_audit_frames(step: int, triggered, falling, settled, episode_ids, force_ids=()) -> None:
        """Render each selected environment from the same 3/4 tracking view used by get-up evaluation."""
        if not audit_episode_ids:
            return

        regular_capture = step < 0 or step % args_cli.audit_render_every_n_steps == 0
        force_ids = set(int(value) for value in force_ids)
        capture_ids = [episode_id for episode_id in audit_episode_ids if regular_capture or episode_id in force_ids]
        if not capture_ids:
            return

        raw_env.sim.forward()
        for episode_id in capture_ids:
            env_index = int((episode_ids == episode_id).nonzero(as_tuple=False).flatten()[0])
            pos = _tensor(robot.data.root_pos_w)[env_index]
            quat = _tensor(robot.data.root_quat_w)[env_index]
            yaw = gc.quat_yaw(*[float(value) for value in quat.tolist()])
            x, y, smooth_yaw = audit_trackers[episode_id].update(float(pos[0]), float(pos[1]), yaw)
            eye, lookat = gc.camera_world_pose(
                x,
                y,
                smooth_yaw,
                azimuth_offset_deg=-45.0,
                distance_m=3.2,
                eye_height_m=1.0,
                lookat_height_m=0.5,
            )
            audit_visualizer.set_camera_view(tuple(eye), tuple(lookat))
            audit_visualizer.render_rgb_array()
            frame = audit_visualizer.render_rgb_array()
            if frame is None or np.asarray(frame).size == 0:
                raise RuntimeError(f"renderer returned no frame for audit episode {episode_id}")
            frame = cv2.resize(
                np.asarray(frame)[..., :3],
                (args_cli.audit_width, args_cli.audit_height),
                interpolation=cv2.INTER_AREA,
            )

            expectation = audit_expectations[episode_id]
            episode = expectation["episode"]
            phase = "walking"
            if bool(triggered[env_index]):
                phase = "disturbed"
            if bool(falling[env_index]):
                phase = "falling"
            if bool(settled[env_index]):
                phase = "settled"
            elapsed_s = max(0.0, (step + 1) * raw_env.step_dt)
            lines = [
                f"episode: {episode_id} | split: {episode['split']}",
                f"command: {episode['command_family']} {list(round(float(v), 2) for v in episode['command'])}",
                f"disturbance: {episode['disturbance']} at {episode['disturbance_time_s']:.2f}s",
                f"archive category: {expectation['category']}",
                f"phase: {phase} | t: {elapsed_s:.2f}s",
            ]
            rendered = gc.draw_overlay(frame, lines)
            frame_path = os.path.join(audit_frame_dirs[episode_id], f"frame-{audit_frame_count[episode_id]:05d}.png")
            if not cv2.imwrite(frame_path, cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)):
                raise RuntimeError(f"could not write audit frame {frame_path}")
            audit_frame_count[episode_id] += 1

            if episode_id in force_ids:
                image_path = os.path.join(audit_dir, f"episode-{episode_id:03d}-settled.png")
                cv2.imwrite(image_path, cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
                audit_settled_images[episode_id] = image_path

    snapshot_times = sorted({float(value) for value in args_cli.snapshot_times_s.split(",") if value.strip()})
    if any(value < 0.0 for value in snapshot_times):
        raise ValueError("snapshot times must be non-negative")
    snapshot_steps = torch.tensor(
        [max(0, round(value / raw_env.step_dt)) for value in snapshot_times], device=device, dtype=torch.long
    )
    warmup_min_steps = max(1, round(args_cli.warmup_s_min / raw_env.step_dt))
    warmup_max_steps = max(warmup_min_steps, round(args_cli.warmup_s_max / raw_env.step_dt))
    round_timeout_steps = max(warmup_max_steps + 1, round(args_cli.round_timeout_s / raw_env.step_dt))
    settle_min_steps = max(1, round(args_cli.settle_min_s / raw_env.step_dt))
    push_interval_steps = max(1, round(args_cli.push_interval_s / raw_env.step_dt))

    settled_records: list[dict] = []
    snapshots: list[dict] = []
    episodes: list[dict] = []
    started = time.time()
    total_spawned = 0
    unique_records: list[dict] = []
    duplicate_count = 0

    with torch.inference_mode():
        for round_index in range(args_cli.max_rounds):
            if (time.time() - started) / 60.0 >= args_cli.max_minutes:
                break
            if len(unique_records) >= args_cli.target_states:
                break

            obs, _ = env.reset()
            set_limp(raw_env, all_ids, False)
            episode_ids = round_index * num_envs + all_ids
            disturbance_ids = episode_ids.remainder(len(DISTURBANCES))
            commands, command_families = _sample_commands(episode_ids, device)
            disturbance_steps = torch.randint(warmup_min_steps, warmup_max_steps + 1, (num_envs,), device=device)
            triggered = torch.zeros(num_envs, dtype=torch.bool, device=device)
            falling = torch.zeros_like(triggered)
            limp = torch.zeros_like(triggered)
            settled = torch.zeros_like(triggered)
            push_count = torch.zeros(num_envs, dtype=torch.long, device=device)
            next_push_step = disturbance_steps.clone()
            captured = torch.zeros(num_envs, len(snapshot_times), dtype=torch.bool, device=device)
            first_push = torch.zeros(num_envs, 2, device=device)

            if audit_episode_ids:
                for episode_id in audit_episode_ids:
                    env_index = episode_id
                    expectation = audit_expectations[episode_id]["episode"]
                    if not torch.allclose(commands[env_index].cpu(), expectation["command"], atol=1.0e-7, rtol=0.0):
                        raise RuntimeError(f"episode {episode_id} command does not reproduce the archive")
                    actual_time = float(disturbance_steps[env_index]) * raw_env.step_dt
                    if abs(actual_time - float(expectation["disturbance_time_s"])) > 1.0e-7:
                        raise RuntimeError(f"episode {episode_id} disturbance time does not reproduce the archive")
                if args_cli.audit_probe_only:
                    probe_ids = torch.tensor(audit_episode_ids, device=device, dtype=torch.long)
                    root_pose = torch.cat(
                        [
                            _tensor(robot.data.root_pos_w)[probe_ids].clone(),
                            _tensor(robot.data.root_quat_w)[probe_ids].clone(),
                        ],
                        dim=1,
                    )
                    joint_pos = _tensor(robot.data.joint_pos)[probe_ids].clone()
                    for row, episode_id in enumerate(audit_episode_ids):
                        expected = audit_expectations[episode_id]["settled"]
                        root_pose[row, 2] = raw_env.scene.env_origins[episode_id, 2] + float(expected["root_height"])
                        root_pose[row, 3:] = expected["root_quat"].to(device=device)
                        joint_pos[row] = expected["joint_pos"].to(device=device)
                    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=probe_ids)
                    robot.write_root_velocity_to_sim_index(
                        root_velocity=torch.zeros(len(probe_ids), 6, device=device), env_ids=probe_ids
                    )
                    robot.write_joint_state_to_sim(
                        joint_pos,
                        torch.zeros_like(joint_pos),
                        env_ids=probe_ids,
                    )
                    # The PhysX scene-data provider publishes transforms after
                    # a solver step.  Advance one substep so the visual probe
                    # proves the injected archive pose rather than the reset
                    # pose that preceded it.
                    raw_env.sim.step(render=False)
                    raw_env.scene.update(dt=raw_env.physics_dt)
                    triggered[probe_ids] = True
                    falling[probe_ids] = True
                    settled[probe_ids] = True
                capture_audit_frames(-1, triggered, falling, settled, episode_ids)
                if args_cli.audit_probe_only:
                    probe_records = []
                    for episode_id in audit_episode_ids:
                        frame_path = Path(audit_frame_dirs[episode_id]) / "frame-00000.png"
                        probe_records.append(
                            {
                                "episode_id": episode_id,
                                "command_family": audit_expectations[episode_id]["episode"]["command_family"],
                                "frame": str(frame_path),
                                "sha256": _sha256(str(frame_path)),
                            }
                        )
                    probe_path = Path(output_dir) / "audit-probe.json"
                    probe_path.write_text(
                        json.dumps({"schema_version": 1, "status": "captured", "episodes": probe_records}, indent=2)
                        + "\n"
                    )
                    close_env(env)
                    return {"status": "succeeded", "visual_probe": str(probe_path)}

            for step in range(round_timeout_steps):
                command_term.command.copy_(commands)
                action = policy(obs["policy"])
                if action.shape != (num_envs, raw_env.action_manager.total_action_dim):
                    raise RuntimeError(
                        f"walking policy returned {tuple(action.shape)}; environment expects "
                        f"({num_envs}, {raw_env.action_manager.total_action_dim})"
                    )
                obs, _, terminated, truncated, _ = env.step(action)
                if bool((terminated | truncated).any()):
                    raise RuntimeError("a collector-owned episode reset unexpectedly; terminations must stay disabled")

                new_trigger = ~triggered & (step >= disturbance_steps)
                triggered |= new_trigger

                # Policy-loss modes enter the explicit damping-only shutdown at
                # the selected gait phase.  Push-only episodes keep the walker
                # in control until it has actually lost balance.
                policy_loss = new_trigger & (disturbance_ids != 0)
                if bool(policy_loss.any()):
                    set_limp_mask(raw_env, all_ids, limp | policy_loss)
                    limp |= policy_loss

                push_due = triggered & (disturbance_ids != 1) & ~falling & (step >= next_push_step)
                push_due &= push_count < args_cli.max_pushes
                if bool(push_due.any()):
                    heading = torch.rand(num_envs, device=device) * (2.0 * math.pi)
                    magnitude = args_cli.push_base_mps + args_cli.push_increment_mps * push_count
                    delta = torch.stack([magnitude * torch.cos(heading), magnitude * torch.sin(heading)], dim=1)
                    root_velocity = _tensor(robot.data.root_vel_w).clone()
                    root_velocity[push_due, :2] += delta[push_due]
                    robot.write_root_velocity_to_sim(root_velocity)
                    first = push_due & (push_count == 0)
                    first_push[first] = delta[first]
                    push_count[push_due] += 1
                    next_push_step[push_due] += push_interval_steps

                root_quat = _tensor(robot.data.root_quat_w)
                root_height = _tensor(robot.data.root_pos_w)[:, 2] - raw_env.scene.env_origins[:, 2]
                tilt = _root_tilt(root_quat)
                newly_falling = triggered & ~falling & ((tilt > math.radians(35.0)) | (root_height < 0.48))
                falling |= newly_falling
                push_fall = newly_falling & (disturbance_ids == 0) & ~limp
                if bool(push_fall.any()):
                    set_limp_mask(raw_env, all_ids, limp | push_fall)
                    limp |= push_fall

                elapsed = step - disturbance_steps
                for snapshot_index, target_step in enumerate(snapshot_steps.tolist()):
                    due = triggered & falling & ~captured[:, snapshot_index] & (elapsed >= target_step)
                    for env_index in due.nonzero(as_tuple=False).flatten().tolist():
                        snapshots.append(
                            _snapshot_record(
                                raw_env,
                                robot,
                                env_index,
                                int(episode_ids[env_index]),
                                int(disturbance_ids[env_index]),
                                commands[env_index],
                                float(elapsed[env_index]) * raw_env.step_dt,
                            )
                        )
                    captured[due, snapshot_index] = True

                check_settle = step % 10 == 0 and step >= warmup_min_steps + settle_min_steps
                if check_settle:
                    root_lin = _tensor(robot.data.root_lin_vel_w).norm(dim=-1)
                    root_ang = _tensor(robot.data.root_ang_vel_w).norm(dim=-1)
                    joint_vel = _tensor(robot.data.joint_vel)
                    torso_q, pelvis_h, body_low, knee_h, body_index, min_bottom = compute_label_inputs(
                        robot, spheres, None
                    )
                    labels, features = label_fallen_states(torso_q, pelvis_h, body_low, knee_h, body_index)
                    finite = torch.isfinite(
                        torch.cat(
                            [
                                _tensor(robot.data.root_pos_w),
                                root_quat,
                                _tensor(robot.data.joint_pos),
                                joint_vel,
                            ],
                            dim=-1,
                        )
                    ).all(dim=-1)
                    enough_time = elapsed >= settle_min_steps
                    physical = (
                        finite
                        & falling
                        & limp
                        & enough_time
                        & (root_lin <= MAX_ROOT_SPEED)
                        & (root_ang <= MAX_ROOT_ANG_SPEED)
                        & (joint_vel.abs().amax(dim=-1) <= MAX_JOINT_SPEED)
                        & (min_bottom >= -MAX_PENETRATION)
                    )
                    accepted = physical & (labels >= 0) & (labels < len(CACHED_CATEGORIES)) & ~settled
                    for env_index in accepted.nonzero(as_tuple=False).flatten().tolist():
                        settled_record = {
                            "episode_id": int(episode_ids[env_index]),
                            "disturbance_id": int(disturbance_ids[env_index]),
                            "command": commands[env_index].detach().cpu(),
                            "root_height": float(root_height[env_index]),
                            "root_quat": root_quat[env_index].detach().cpu(),
                            "joint_pos": _tensor(robot.data.joint_pos)[env_index].detach().cpu(),
                            "joint_vel": joint_vel[env_index].detach().cpu(),
                            "label": int(labels[env_index]),
                            "root_speed": float(root_lin[env_index]),
                            "root_ang_speed": float(root_ang[env_index]),
                            "min_bottom": float(min_bottom[env_index]),
                            "features": {name: value[env_index].detach().cpu() for name, value in features.items()},
                        }
                        settled_records.append(settled_record)
                        episode_id = int(episode_ids[env_index])
                        if episode_id in audit_expectations:
                            audit_observed[episode_id] = settled_record
                    settled |= accepted

                    accepted_audit_ids = [
                        int(episode_ids[index])
                        for index in accepted.nonzero(as_tuple=False).flatten().tolist()
                        if int(episode_ids[index]) in audit_expectations
                    ]
                    if accepted_audit_ids:
                        capture_audit_frames(step, triggered, falling, settled, episode_ids, accepted_audit_ids)

                capture_audit_frames(step, triggered, falling, settled, episode_ids)

                if audit_episode_ids and all(bool(settled[episode_id]) for episode_id in audit_episode_ids):
                    break
                if not audit_episode_ids and bool(settled.all()):
                    break

            total_spawned += num_envs
            for env_index in range(num_envs):
                episodes.append(
                    {
                        "episode_id": int(episode_ids[env_index]),
                        "split": episode_split(args_cli.seed, int(episode_ids[env_index]), args_cli.heldout_fraction),
                        "disturbance": DISTURBANCES[int(disturbance_ids[env_index])],
                        "command_family": COMMAND_FAMILIES[int(command_families[env_index])],
                        "command": commands[env_index].detach().cpu(),
                        "disturbance_time_s": float(disturbance_steps[env_index]) * raw_env.step_dt,
                        "push_count": int(push_count[env_index]),
                        "first_push_xy_mps": first_push[env_index].detach().cpu(),
                        "fell": bool(falling[env_index]),
                        "settled_accepted": bool(settled[env_index]),
                    }
                )

            # Split assignment already belongs to each complete episode.  Pose
            # deduplication now removes repeated body arrangements globally, so
            # the held-out cache cannot contain a quantized duplicate of train.
            annotated = []
            for record in settled_records:
                record = dict(record)
                record["split"] = episode_split(args_cli.seed, record["episode_id"], args_cli.heldout_fraction)
                annotated.append(record)
            unique_records, duplicate_count = deduplicate_settled(annotated)
            counts = {category: 0 for category in CACHED_CATEGORIES}
            for record in unique_records:
                counts[CACHED_CATEGORIES[record["label"]]] += 1
            print(
                f"[fall-cache] round {round_index + 1}: accepted={int(settled.sum())}/{num_envs} "
                f"raw={len(settled_records)} unique={len(unique_records)} duplicates={duplicate_count} "
                f"categories={counts}",
                flush=True,
            )

    unique_records = unique_records[: args_cli.target_states]
    train_records = [record for record in unique_records if record["split"] == "train"]
    heldout_records = [record for record in unique_records if record["split"] == "heldout"]
    created = time.strftime("%Y-%m-%d %H:%M:%S %z")
    base_meta = {
        "builder": "scripts/getup/build_fall_rollout_cache.py",
        "asset": "ASIMOV_1_GETUP_CFG",
        "urdf": str(robot.cfg.spawn.asset_path),
        "walking_policy": checkpoint,
        "walking_policy_sha256": _sha256(checkpoint),
        "seed": args_cli.seed,
        "heldout_fraction": args_cli.heldout_fraction,
        "disturbances": DISTURBANCES,
        "command_families": COMMAND_FAMILIES,
        "shutdown": {"mode": "damping_only", "stiffness": 0.0, "damping": 0.5},
        "acceptance": {
            "max_root_speed": MAX_ROOT_SPEED,
            "max_root_ang_speed": MAX_ROOT_ANG_SPEED,
            "max_joint_speed": MAX_JOINT_SPEED,
            "max_penetration": MAX_PENETRATION,
        },
        "host": socket.gethostname(),
        "created": created,
        "args": vars(args_cli),
    }

    archive_path = os.path.join(output_dir, "fall-episodes.pt")
    save_torch_atomic(
        archive_path,
        {
            "version": ARCHIVE_FORMAT_VERSION,
            "joint_names": list(robot.joint_names),
            "categories": GETUP_CATEGORIES,
            "disturbances": DISTURBANCES,
            "episodes": episodes,
            "snapshots": snapshots,
            "settled_records": settled_records,
            "meta": base_meta,
        },
    )

    cache_paths = {}
    for split, records in (("train", train_records), ("heldout", heldout_records)):
        if not records:
            continue
        cache = build_fallen_cache(
            records,
            list(robot.joint_names),
            GETUP_CATEGORIES,
            base_meta
            | {
                "split": split,
                "counts": {
                    category: sum(record["label"] == index for record in records)
                    for index, category in enumerate(CACHED_CATEGORIES)
                },
            },
        )
        cache_path = os.path.join(output_dir, f"fallen-{split}.pt")
        save_torch_atomic(cache_path, cache)
        cache_paths[split] = cache_path

    summary = {
        "schema_version": 1,
        "status": "succeeded" if unique_records else "no_accepted_states",
        "walking_policy": checkpoint,
        "walking_policy_sha256": base_meta["walking_policy_sha256"],
        "spawned_episodes": total_spawned,
        "episodes_with_fall": sum(episode["fell"] for episode in episodes),
        "accepted_settled_raw": len(settled_records),
        "duplicates_removed": duplicate_count,
        "unique_settled": len(unique_records),
        "train_states": len(train_records),
        "heldout_states": len(heldout_records),
        "counts": {
            split: {
                category: sum(record["label"] == index for record in records)
                for index, category in enumerate(CACHED_CATEGORIES)
            }
            for split, records in (("train", train_records), ("heldout", heldout_records))
        },
        "disturbance_counts": {
            disturbance: {
                "episodes": sum(episode["disturbance"] == disturbance for episode in episodes),
                "falls": sum(episode["disturbance"] == disturbance and episode["fell"] for episode in episodes),
                "accepted": sum(
                    episode["disturbance"] == disturbance and episode["settled_accepted"] for episode in episodes
                ),
            }
            for disturbance in DISTURBANCES
        },
        "command_counts": {
            family: sum(episode["command_family"] == family for episode in episodes) for family in COMMAND_FAMILIES
        },
        "archive": archive_path,
        "caches": cache_paths,
        "artifacts": {},
        "wall_time_s": time.time() - started,
    }
    for path in [archive_path, *cache_paths.values()]:
        summary["artifacts"][os.path.basename(path)] = {"bytes": os.path.getsize(path), "sha256": _sha256(path)}

    if audit_episode_ids:
        audit_records = []
        for episode_id in audit_episode_ids:
            if episode_id not in audit_observed:
                raise RuntimeError(f"audit episode {episode_id} did not reach an accepted settled state")
            if episode_id not in audit_settled_images:
                raise RuntimeError(f"audit episode {episode_id} has no settled image")

            expected = audit_expectations[episode_id]["settled"]
            observed = audit_observed[episode_id]
            quat_error = min(
                float((observed["root_quat"] - expected["root_quat"]).abs().max()),
                float((observed["root_quat"] + expected["root_quat"]).abs().max()),
            )
            joint_error = float((observed["joint_pos"] - expected["joint_pos"]).abs().max())
            height_error = abs(float(observed["root_height"]) - float(expected["root_height"]))
            if observed["label"] != expected["label"]:
                raise RuntimeError(f"audit episode {episode_id} settled into the wrong category")
            if max(quat_error, joint_error, height_error) > 1.0e-3:
                raise RuntimeError(
                    f"audit episode {episode_id} diverged from archive: height={height_error:.6f}, "
                    f"quat={quat_error:.6f}, joint={joint_error:.6f}"
                )

            expectation = audit_expectations[episode_id]
            episode = expectation["episode"]
            audit_records.append(
                {
                    "episode_id": episode_id,
                    "command_family": episode["command_family"],
                    "disturbance": episode["disturbance"],
                    "split": episode["split"],
                    "category": expectation["category"],
                    "frames_dir": audit_frame_dirs[episode_id],
                    "settled_image": audit_settled_images[episode_id],
                    "frames": audit_frame_count[episode_id],
                    "max_abs_error": {
                        "root_height": height_error,
                        "root_quat": quat_error,
                        "joint_pos": joint_error,
                    },
                }
            )
        audit_manifest_path = os.path.join(output_dir, "audit-manifest.json")
        Path(audit_manifest_path).write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "verified",
                    "source_archive": os.path.abspath(os.path.expanduser(args_cli.audit_archive)),
                    "source_archive_sha256": _sha256(os.path.abspath(os.path.expanduser(args_cli.audit_archive))),
                    "episodes": audit_records,
                },
                indent=2,
            )
            + "\n"
        )
        summary["visual_audit"] = audit_manifest_path

    summary_path = os.path.join(output_dir, "summary.json")
    Path(summary_path).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    close_env(env)
    return summary


def main() -> None:
    env_cfg, _ = resolve_task_config(args_cli.task, args_cli.agent)
    _configure_collection(env_cfg)
    with launch_simulation(env_cfg, args_cli):
        summary = _collect(env_cfg)
    if summary["status"] != "succeeded":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
