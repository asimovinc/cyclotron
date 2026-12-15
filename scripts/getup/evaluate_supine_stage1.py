#!/usr/bin/env python3
"""Evaluate every held-out supine reset once with the current Isaac Lab 3 runtime."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import os
import sys
from pathlib import Path

import torch

from isaaclab.app import launch_simulation
from isaaclab_rl.entrypoints.common import close_env, create_isaaclab_env, set_hydra_args
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "rsl_rl"))

import cli_args  # noqa: E402, isort: skip
import _common as gc  # noqa: E402

import cyclotron.tasks  # noqa: E402, F401
from cyclotron.policy_loading import load_policy  # noqa: E402
from cyclotron.tasks.getup import mdp  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--num_envs", type=int, required=True)
parser.add_argument("--seed", type=int, default=4242)
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--render_dir", default=None, help="Optional directory for a 10 fps PNG replay of env 0.")
cli_args.add_rsl_rl_args(parser)
cli_args.add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
args_cli.frontend = "torch"
set_hydra_args(hydra_args)


def _evaluation_case_ids(num_envs: int) -> tuple[list[int], str]:
    cache_path = os.environ.get("ASIMOV_GETUP_CACHE")
    if not cache_path:
        return list(range(num_envs)), "fixed_canonical_pose"
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    mask = cache["label"].long() == 0
    return [int(value) for value in cache["features"]["episode_id"].long()[mask].tolist()], "heldout_cache"


def _apply_checkpoint_contract(raw_env, checkpoint: str) -> dict:
    state = gc.load_curriculum_state(checkpoint)
    contract = state.get("action_contract") if state else None
    if not contract:
        raise RuntimeError(f"no action_contract found beside {checkpoint}")
    term = raw_env.action_manager.get_term("joint_pos")
    term.set_bound_scale(torch.tensor(contract["bound_scale"], device=raw_env.device))
    term.beta = float(contract["beta"])
    clip = dict(zip(contract["joint_names"], contract["bound_scale"]))
    mdp.set_effort_scale(raw_env, clip, asset_name="robot")
    live = term.contract()
    if live["joint_names"] != contract["joint_names"]:
        raise RuntimeError("checkpoint and live action contracts use different joint orders")
    if max(abs(a - b) for a, b in zip(live["bound_scale"], contract["bound_scale"])) > 1e-6:
        raise RuntimeError("checkpoint bound scale did not reach the live action term")
    if abs(float(live["beta"]) - float(contract["beta"])) > 1e-6:
        raise RuntimeError("checkpoint beta did not reach the live action term")
    return live


def _fraction(mask: torch.Tensor) -> float:
    return float(mask.float().mean().item())


def main() -> None:
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 16.0  # evaluator stops at 15 s, before the task can auto-reset
    env_cfg.seed = args_cli.seed
    agent_cfg.seed = args_cli.seed
    if args_cli.render_dir:
        from isaaclab.visualizers.visualizer_cfg import VisualizerCfg

        visualizer_cfg = env_cfg.sim.default_visualizer_cfg or VisualizerCfg()
        env_cfg.sim.default_visualizer_cfg = visualizer_cfg
        visualizer_cfg.origin_type = "asset"
        visualizer_cfg.origin_env_index = 0
        visualizer_cfg.origin_track_path = "robot"
        visualizer_cfg.eye = (3.2, -3.2, 1.0)
        visualizer_cfg.lookat = (0.0, 0.0, 0.5)
        visualizer_cfg.headless = True
        env_cfg.viewer.resolution = (960, 540)
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    evaluation_case_ids, pose_source = _evaluation_case_ids(args_cli.num_envs)
    if len(evaluation_case_ids) < args_cli.num_envs:
        raise RuntimeError(
            f"requested {args_cli.num_envs} environments but the held-out cache has only "
            f"{len(evaluation_case_ids)} supine states"
        )
    evaluation_case_ids = evaluation_case_ids[: args_cli.num_envs]
    evaluation_heading = "canonical supine pose" if pose_source == "fixed_canonical_pose" else "held-out supine pose"

    with launch_simulation(env_cfg, args_cli):
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        raw_env = env.unwrapped
        action_contract = _apply_checkpoint_contract(raw_env, args_cli.checkpoint)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        load_policy(runner, args_cli.checkpoint, agent_cfg.class_name, "")
        policy = runner.get_inference_policy(device=raw_env.device)

        n = args_cli.num_envs
        standing_run_s = torch.zeros(n, device=raw_env.device)
        standing_run_start_s = torch.full((n,), float("inf"), device=raw_env.device)
        success_1s = torch.zeros(n, dtype=torch.bool, device=raw_env.device)
        success_g1 = torch.zeros_like(success_1s)
        time_to_stand_s = torch.full((n,), float("nan"), device=raw_env.device)
        head_contact_steps = torch.zeros(n, device=raw_env.device)
        peak_torque_nm = torch.zeros(n, device=raw_env.device)
        peak_tau_hat = torch.zeros(n, device=raw_env.device)
        peak_joint_speed = torch.zeros(n, device=raw_env.device)
        thermal_proxy_peak = torch.zeros(n, device=raw_env.device)
        pelvis_height_peak = torch.zeros(n, device=raw_env.device)
        torso_tilt_min = torch.full((n,), float("inf"), device=raw_env.device)
        torso_clearance_peak = torch.zeros(n, device=raw_env.device)
        feet_to_pelvis_xy_min = torch.full((n,), float("inf"), device=raw_env.device)
        action_delta_sq = torch.zeros(n, device=raw_env.device)
        previous_action = None
        robot = raw_env.scene["robot"]
        contact_sensor = raw_env.scene.sensors[mdp.BODY_CONTACT_SENSOR]
        contact_body_names = list(contact_sensor.body_names)
        contact_steps = torch.zeros(n, len(contact_body_names), device=raw_env.device)
        contact_force_peak = torch.zeros_like(contact_steps)
        torso_ids, _ = robot.find_bodies(mdp.TORSO_BODY_NAME)
        foot_ids, _ = robot.find_bodies(list(mdp.FEET_BODY_NAMES), preserve_order=True)
        if len(torso_ids) != 1 or len(foot_ids) != 2:
            raise RuntimeError(f"contact diagnostics could not resolve torso={torso_ids}, feet={foot_ids}")
        contact_timeline = []
        render_dir = Path(args_cli.render_dir) if args_cli.render_dir else None
        visualizer = None
        if render_dir:
            import cv2
            import numpy as np

            render_dir.mkdir(parents=True, exist_ok=True)
            visualizer = next(
                (item for item in raw_env.sim.visualizers if hasattr(item, "render_rgb_array")),
                None,
            )
            if visualizer is None:
                raise RuntimeError("--render_dir requires the Kit visualizer; launch with --viz kit")

        obs = env.get_observations()
        steps = int(round(15.0 / raw_env.step_dt))
        for step in range(steps):
            with torch.inference_mode():
                action = policy(obs)
                obs, _, dones, _ = env.step(action)
                policy.reset(dones)

            elapsed_s = (step + 1) * raw_env.step_dt
            standing = mdp.is_standing(raw_env)
            newly_standing = standing & (standing_run_s == 0.0)
            standing_run_start_s = torch.where(
                newly_standing, torch.full_like(standing_run_start_s, elapsed_s), standing_run_start_s
            )
            standing_run_s = torch.where(standing, standing_run_s + raw_env.step_dt, torch.zeros_like(standing_run_s))
            newly_successful = (standing_run_s >= 1.0 - 1e-6) & ~success_1s
            time_to_stand_s = torch.where(newly_successful, standing_run_start_s, time_to_stand_s)
            success_1s |= newly_successful
            success_g1 |= (standing_run_start_s <= 6.0 + 1e-6) & (standing_run_s >= 5.0 - 1e-6)
            standing_run_start_s = torch.where(
                standing, standing_run_start_s, torch.full_like(standing_run_start_s, float("inf"))
            )

            torque = robot.data.applied_torque.torch.abs()
            effort_limit = mdp.current_effort_limits(raw_env).clamp(min=1e-6)
            peak_torque_nm = torch.maximum(peak_torque_nm, torque.amax(dim=1))
            peak_tau_hat = torch.maximum(peak_tau_hat, (torque / effort_limit).amax(dim=1))
            peak_joint_speed = torch.maximum(peak_joint_speed, robot.data.joint_vel.torch.abs().amax(dim=1))
            head_contact_steps += (mdp.head_contact(raw_env) > 0).float()
            state = mdp.ensure_state(raw_env)
            thermal_proxy_peak = torch.maximum(thermal_proxy_peak, state.thermal.amax(dim=1))
            pelvis_now = mdp.pelvis_height(raw_env)
            tilt_now = mdp.torso_tilt(raw_env)
            torso_clearance_now = robot.data.body_link_pos_w.torch[:, torso_ids[0], 2] - raw_env.scene.env_origins[:, 2]
            pelvis_height_peak = torch.maximum(pelvis_height_peak, pelvis_now)
            torso_tilt_min = torch.minimum(torso_tilt_min, tilt_now)
            torso_clearance_peak = torch.maximum(torso_clearance_peak, torso_clearance_now)
            foot_xy = robot.data.body_link_pos_w.torch[:, foot_ids, :2]
            pelvis_xy = robot.data.root_pos_w.torch[:, None, :2]
            feet_to_pelvis_xy = (foot_xy - pelvis_xy).norm(dim=-1).mean(dim=1)
            feet_to_pelvis_xy_min = torch.minimum(feet_to_pelvis_xy_min, feet_to_pelvis_xy)
            force_history = contact_sensor.data.net_normal_forces_w_history.torch
            if force_history is None:
                contact_force = contact_sensor.data.net_normal_forces_w.torch.norm(dim=-1)
            else:
                contact_force = force_history.norm(dim=-1).amax(dim=1)
            contact_steps += (contact_force > 1.0).float()
            contact_force_peak = torch.maximum(contact_force_peak, contact_force)
            effective_action = raw_env.action_manager.get_term("joint_pos").filtered_actions.clone()
            if previous_action is not None:
                action_delta_sq += (effective_action - previous_action).square().mean(dim=1)
            previous_action = effective_action
            if render_dir and step % 5 == 0:
                env0_forces = contact_force[0].detach().cpu()
                active_contacts = [
                    {"body": name, "force_n": float(force)}
                    for name, force in zip(contact_body_names, env0_forces.tolist())
                    if force > 1.0
                ]
                active_contacts.sort(key=lambda item: item["force_n"], reverse=True)
                contact_timeline.append(
                    {
                        "time_s": elapsed_s,
                        "pelvis_height_m": float(pelvis_now[0].item()),
                        "torso_tilt_rad": float(tilt_now[0].item()),
                        "torso_clearance_m": float(torso_clearance_now[0].item()),
                        "feet_to_pelvis_xy_m": float(feet_to_pelvis_xy[0].item()),
                        "active_contacts": active_contacts,
                    }
                )
                raw_env.sim.forward()
                pos = robot.data.root_pos_w.torch[0]
                eye = (float(pos[0]) + 3.2, float(pos[1]) - 3.2, 1.0)
                lookat = (float(pos[0]), float(pos[1]), 0.5)
                visualizer.set_camera_view(eye, lookat)
                visualizer.render_rgb_array()
                frame = visualizer.render_rgb_array()
                if frame is None or np.asarray(frame).size == 0:
                    raise RuntimeError("renderer returned no frame")
                frame = cv2.resize(np.asarray(frame)[..., :3], (960, 540), interpolation=cv2.INTER_AREA)
                rendered = gc.draw_overlay(
                    frame,
                    [
                        f"{evaluation_heading} 1/{n} | checkpoint evaluation",
                        f"t: {elapsed_s:.2f}s | stable stand: {bool(success_1s[0])}",
                        f"pelvis: {float(pelvis_now[0]):.3f} m | torso tilt: {float(tilt_now[0]):.2f} rad",
                        "contacts: " + ", ".join(item["body"] for item in active_contacts[:4]),
                    ],
                )
                path = render_dir / f"frame-{step // 5:05d}.png"
                if not cv2.imwrite(str(path), cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)):
                    raise RuntimeError(f"could not write {path}")

        action_jitter_rms = torch.sqrt(action_delta_sq / max(1, steps - 1))
        finite_tts = time_to_stand_s[torch.isfinite(time_to_stand_s)]
        per_pose = []
        for index, episode_id in enumerate(evaluation_case_ids):
            per_pose.append(
                {
                    "cache_index": index,
                    "source_episode_id": episode_id,
                    "success_1s": bool(success_1s[index].item()),
                    "success_g1": bool(success_g1[index].item()),
                    "time_to_stand_s": (
                        float(time_to_stand_s[index].item()) if torch.isfinite(time_to_stand_s[index]) else None
                    ),
                    "head_contact_steps": int(head_contact_steps[index].item()),
                    "peak_torque_nm": float(peak_torque_nm[index].item()),
                    "peak_joint_speed_rad_s": float(peak_joint_speed[index].item()),
                    "pelvis_height_peak_m": float(pelvis_height_peak[index].item()),
                    "torso_tilt_min_rad": float(torso_tilt_min[index].item()),
                    "torso_clearance_peak_m": float(torso_clearance_peak[index].item()),
                    "feet_to_pelvis_xy_min_m": float(feet_to_pelvis_xy_min[index].item()),
                }
            )

        contact_duration_mean_s = contact_steps.mean(dim=0) * raw_env.step_dt
        contact_force_peak_max = contact_force_peak.amax(dim=0)

        metrics = {
            "schema_version": 1,
            "checkpoint": str(Path(args_cli.checkpoint).resolve()),
            "task": args_cli.task,
            "pose_source": pose_source,
            "heldout_pose_count": n,
            "evaluation_seconds": 15.0,
            "cache_assignment": "round_robin",
            "action_contract": action_contract,
            "overall": {
                "success_rate_1s": _fraction(success_1s),
                "success_rate_g1": _fraction(success_g1),
                "time_to_stand_p50_s": float(finite_tts.median().item()) if finite_tts.numel() else None,
                "head_contact_pose_rate": _fraction(head_contact_steps > 0),
                "peak_torque_nm_max": float(peak_torque_nm.max().item()),
                "peak_joint_speed_rad_s_max": float(peak_joint_speed.max().item()),
                "peak_tau_hat_max": float(peak_tau_hat.max().item()),
                "thermal_proxy_peak_max": float(thermal_proxy_peak.max().item()),
                "action_jitter_rms_mean": float(action_jitter_rms.mean().item()),
                "pelvis_height_peak_max_m": float(pelvis_height_peak.max().item()),
                "torso_tilt_min_rad": float(torso_tilt_min.min().item()),
                "torso_clearance_peak_max_m": float(torso_clearance_peak.max().item()),
                "feet_to_pelvis_xy_min_m": float(feet_to_pelvis_xy_min.min().item()),
                "contact_duration_mean_s_by_body": dict(zip(contact_body_names, contact_duration_mean_s.tolist())),
                "contact_force_peak_max_n_by_body": dict(zip(contact_body_names, contact_force_peak_max.tolist())),
            },
            "per_pose": per_pose,
        }
        output_dir = Path(args_cli.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        if render_dir:
            (output_dir / "contact-timeline.json").write_text(json.dumps(contact_timeline, indent=2) + "\n")
        print(json.dumps(metrics["overall"], indent=2), flush=True)
        close_env(env)


if __name__ == "__main__":
    main()
