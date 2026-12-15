#!/usr/bin/env python3
"""Train and evaluate the first walking-fall supine Stage-I policy."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch

# This orchestration file is launched directly rather than through the installed Cyclotron package.  Put the source
# tree on the import path before loading the Torch-only warm-start helper; subprocesses receive the same path through
# ``PYTHONPATH`` below.
_CYCLOTRON_SOURCE = Path("/workspace/cyclotron/source/cyclotron")
if _CYCLOTRON_SOURCE.exists():
    sys.path.insert(0, str(_CYCLOTRON_SOURCE))

from cyclotron.tasks.getup.agents.warm_start import build as build_warm_start

OUTPUT_ROOT = Path("/outputs")
TRAIN_CACHE = Path("/inputs/fallen-train.pt")
HELDOUT_CACHE = Path("/inputs/fallen-heldout.pt")
ISAACLAB_LAUNCHER = Path("/workspace/isaaclab/isaaclab.sh")
TRAIN_SCRIPT = Path("/workspace/cyclotron/scripts/rsl_rl/train.py")
EVALUATE_SCRIPT = Path("/workspace/cyclotron/scripts/getup/evaluate_supine_stage1.py")
ASSIST_BANDS = os.environ.get("EPSILON_SUPINE_ASSIST_BANDS") == "1"
TORSO_SHAPED = os.environ.get("EPSILON_SUPINE_TORSO_SHAPED") == "1"
REFERENCE_TRACK = os.environ.get("EPSILON_SUPINE_REFERENCE_TRACK") == "1"
ZERO_ASSIST = REFERENCE_TRACK or TORSO_SHAPED or os.environ.get("EPSILON_SUPINE_ZERO_ASSIST") == "1"
CANONICAL = ZERO_ASSIST or os.environ.get("EPSILON_SUPINE_CANONICAL") == "1"
REUSE_EXPERIMENT = os.environ.get("EPSILON_SUPINE_REUSE_EXPERIMENT") == "1"
WARM_START_SOURCE = os.environ.get("EPSILON_SUPINE_WARM_START_SOURCE")
TRAIN_TASK = (
    "Asimov1-GetUp-Supine-ReferenceTrack-v0"
    if REFERENCE_TRACK
    else "Asimov1-GetUp-Supine-Canonical-TorsoShaped-v0"
    if TORSO_SHAPED
    else "Asimov1-GetUp-Supine-Canonical-ZeroAssist-v0" if ZERO_ASSIST
    else "Asimov1-GetUp-Supine-Canonical-v0" if CANONICAL
    else "Asimov1-GetUp-Supine-AssistBands-v0" if ASSIST_BANDS else "Asimov1-GetUp-Supine-Stage1-v0"
)
PLAY_TASK = (
    "Asimov1-GetUp-Supine-ReferenceTrack-Play-v0"
    if REFERENCE_TRACK
    else "Asimov1-GetUp-Supine-Canonical-Play-v0" if CANONICAL else "Asimov1-GetUp-Supine-Stage1-Play-v0"
)
EXPERIMENT_NAME = (
    "asimov1_getup_supine_reference_track"
    if REFERENCE_TRACK
    else "asimov1_getup_supine_canonical_torso_shaped"
    if TORSO_SHAPED
    else "asimov1_getup_supine_canonical_zero_assist" if ZERO_ASSIST
    else "asimov1_getup_supine_canonical" if CANONICAL
    else "asimov1_getup_supine_assist_bands" if ASSIST_BANDS else "asimov1_getup_supine_stage1"
)
SUPINE_INDEX = 0


def _run(command: list[str], environment: dict[str, str]) -> None:
    print(f"[supine-stage1] running: {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=OUTPUT_ROOT, env=environment, check=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_contract(path: Path) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=False)
    labels = data["label"].long()
    episode_ids = data["features"]["episode_id"].long()
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "states": int(labels.numel()),
        "supine_states": int((labels == SUPINE_INDEX).sum().item()),
        "episode_ids": set(int(value) for value in episode_ids.tolist()),
        "categories": list(data["categories"]),
        "urdf": data["meta"].get("urdf"),
    }


def _checkpoint_iteration(path: Path) -> int:
    match = re.fullmatch(r"model_(\d+)\.pt", path.name)
    if match is None:
        raise ValueError(f"unexpected checkpoint filename: {path.name}")
    return int(match.group(1))


def _learning_curve_svg(points: list[dict]) -> str:
    width, height = 1000, 560
    left, right, top, bottom = 90, 40, 55, 85
    plot_width = width - left - right
    plot_height = height - top - bottom
    max_iteration = max(point["iteration"] for point in points) or 1

    def xy(point: dict, key: str) -> tuple[float, float]:
        x = left + plot_width * point["iteration"] / max_iteration
        y = top + plot_height * (1.0 - float(point[key] or 0.0))
        return x, y

    one_second = " ".join(f"{x:.1f},{y:.1f}" for x, y in (xy(point, "success_rate_1s") for point in points))
    g1 = " ".join(f"{x:.1f},{y:.1f}" for x, y in (xy(point, "success_rate_g1") for point in points))
    grid = []
    for tick in range(0, 6):
        value = tick / 5
        y = top + plot_height * (1.0 - value)
        grid.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#30343d"/>'
            f'<text x="{left-15}" y="{y+5:.1f}" text-anchor="end" fill="#aeb4c0">{value:.1f}</text>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#111318"/>
<text x="{left}" y="32" fill="#f4f5f7" font-family="sans-serif" font-size="24">Held-out supine recovery</text>
<g font-family="sans-serif" font-size="14">{''.join(grid)}
<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#aeb4c0"/>
<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#aeb4c0"/>
<polyline points="{one_second}" fill="none" stroke="#ff4d5f" stroke-width="4"/>
<polyline points="{g1}" fill="none" stroke="#52d6c7" stroke-width="4"/>
<text x="{left}" y="{height-35}" fill="#aeb4c0">PPO iteration</text>
<text x="{left+220}" y="{height-35}" fill="#ff4d5f">1 s stable stand</text>
<text x="{left+410}" y="{height-35}" fill="#52d6c7">G1: stand by 6 s + hold 5 s</text>
</g></svg>\n"""


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "/workspace/cyclotron:/workspace/cyclotron/source/cyclotron"
    environment["ACCEPT_EULA"] = "Y"
    environment["OMNI_KIT_ACCEPT_EULA"] = "yes"
    preflight = environment.get("EPSILON_SUPINE_STAGE1_PREFLIGHT") == "1"
    num_envs = 32 if preflight else 256
    default_iterations = 5000 if REFERENCE_TRACK else 500
    training_iterations = 1 if preflight else int(environment.get("EPSILON_SUPINE_ITERATIONS", default_iterations))
    evaluation_episodes = 1 if CANONICAL else 4 if preflight else 35

    if CANONICAL:
        train_contract = {
            "path": None,
            "sha256": None,
            "states": 1,
            "supine_states": 1,
            "episode_ids": set(),
            "categories": ["supine"],
            "urdf": "task-owned fixed canonical pose",
        }
        heldout_contract = dict(train_contract)
        train_environment = environment.copy()
        heldout_environment = environment.copy()
    else:
        train_contract = _cache_contract(TRAIN_CACHE)
        heldout_contract = _cache_contract(HELDOUT_CACHE)
        overlap = train_contract["episode_ids"] & heldout_contract["episode_ids"]
        if overlap:
            raise RuntimeError(f"train/held-out episode leakage: {sorted(overlap)}")
        if train_contract["supine_states"] == 0 or heldout_contract["supine_states"] == 0:
            raise RuntimeError("both caches must contain supine states")
        if train_contract["urdf"] != heldout_contract["urdf"]:
            raise RuntimeError("train and held-out caches were built on different robot assets")
        train_environment = environment | {"ASIMOV_GETUP_CACHE": str(TRAIN_CACHE)}
        heldout_environment = environment | {"ASIMOV_GETUP_CACHE": str(HELDOUT_CACHE)}
    if REUSE_EXPERIMENT:
        run_root = Path("/experiment/logs/rsl_rl") / EXPERIMENT_NAME
    else:
        warm_start = None
        if WARM_START_SOURCE:
            warm_start = OUTPUT_ROOT / "model_reference_warmstart.pt"
            receipt = build_warm_start(WARM_START_SOURCE, str(warm_start), std=0.20, lr=3.0e-4)
            print(f"[supine-stage1] warm start: {json.dumps(receipt, sort_keys=True)}", flush=True)
        command = [
            str(ISAACLAB_LAUNCHER),
            "-p",
            str(TRAIN_SCRIPT),
            "--task",
            TRAIN_TASK,
            "--num_envs",
            str(num_envs),
            "--max_iterations",
            str(training_iterations),
            "--seed",
            "42",
            "--headless",
        ]
        if warm_start is not None:
            command.extend(["--checkpoint", str(warm_start)])
        _run(
            command,
            train_environment,
        )
        run_root = OUTPUT_ROOT / "logs" / "rsl_rl" / EXPERIMENT_NAME

    run_dirs = sorted(path for path in run_root.iterdir() if path.is_dir())
    if len(run_dirs) != 1:
        raise RuntimeError(f"expected one training run under {run_root}, found {run_dirs}")
    run_dir = run_dirs[0]
    checkpoints = sorted(run_dir.glob("model_*.pt"), key=_checkpoint_iteration)
    if not checkpoints:
        raise RuntimeError(f"training wrote no checkpoints under {run_dir}")

    points = []
    for checkpoint in checkpoints:
        iteration = _checkpoint_iteration(checkpoint)
        checkpoint_root = Path("/experiment") if REUSE_EXPERIMENT else OUTPUT_ROOT
        evaluation_dir = OUTPUT_ROOT / "evaluations" / f"iter-{iteration:04d}"
        _run(
            [
                str(ISAACLAB_LAUNCHER),
                "-p",
                str(EVALUATE_SCRIPT),
                "--task",
                PLAY_TASK,
                "--checkpoint",
                str(checkpoint),
                "--num_envs",
                str(evaluation_episodes),
                "--output_dir",
                str(evaluation_dir),
                "--seed",
                "4242",
                "--headless",
            ],
            heldout_environment,
        )
        metrics = json.loads((evaluation_dir / "metrics.json").read_text())
        overall = metrics["overall"]
        points.append(
            {
                "iteration": iteration,
                "checkpoint": str(checkpoint.relative_to(checkpoint_root)),
                "success_rate_1s": overall.get("success_rate_1s"),
                "success_rate_g1": overall.get("success_rate_g1"),
                "time_to_stand_p50_s": overall.get("time_to_stand_p50_s"),
                "peak_tau_hat_max": overall.get("peak_tau_hat_max"),
                "thermal_proxy_peak_max": overall.get("thermal_proxy_peak_max"),
                "peak_nonfoot_force_n_max": overall.get("peak_nonfoot_force_n_max"),
                "action_jitter_rms_mean": overall.get("action_jitter_rms_mean"),
                "pelvis_height_peak_max_m": overall.get("pelvis_height_peak_max_m"),
                "torso_tilt_min_rad": overall.get("torso_tilt_min_rad"),
                "torso_clearance_peak_max_m": overall.get("torso_clearance_peak_max_m"),
                "feet_to_pelvis_xy_min_m": overall.get("feet_to_pelvis_xy_min_m"),
            }
        )

    learning_curve = {
        "schema_version": 1,
        "train_task": TRAIN_TASK,
        "play_task": PLAY_TASK,
        "train_cache": {key: value for key, value in train_contract.items() if key != "episode_ids"},
        "heldout_cache": {key: value for key, value in heldout_contract.items() if key != "episode_ids"},
        "episode_overlap": 0,
        "assistance_contract": (
            "disabled_train_and_evaluation_reference_tracking"
            if REFERENCE_TRACK
            else "disabled_train_and_evaluation_torso_shaped"
            if TORSO_SHAPED
            else "disabled_train_and_evaluation" if ZERO_ASSIST
            else "shared_scalar_threshold_decay" if CANONICAL
            else "fixed_bands_1.0_0.66_0.33_0.0" if ASSIST_BANDS else "threshold_gated_decay"
        ),
        "pose_contract": "fixed_canonical_supine" if CANONICAL else "walking_fall_cache",
        "points": points,
    }
    (OUTPUT_ROOT / "learning-curve.json").write_text(json.dumps(learning_curve, indent=2) + "\n")
    (OUTPUT_ROOT / "learning-curve.svg").write_text(_learning_curve_svg(points))

    final_checkpoint = checkpoints[-1]
    shutil.copyfile(final_checkpoint, OUTPUT_ROOT / "model_final.pt")
    final_iteration = _checkpoint_iteration(final_checkpoint)
    curriculum_candidates = (
        run_dir / f"curriculum_state_{final_iteration}.json",
        run_dir / f"curriculum_state_{final_iteration + 1}.json",
        run_dir / "curriculum_state.json",
    )
    curriculum_state = next((path for path in curriculum_candidates if path.exists()), None)
    if curriculum_state is None and not preflight:
        raise RuntimeError(f"no curriculum state found beside final checkpoint {final_checkpoint}")
    if curriculum_state is None:
        (OUTPUT_ROOT / "curriculum_state_final.json").write_text("{}\n")
    else:
        shutil.copyfile(curriculum_state, OUTPUT_ROOT / "curriculum_state_final.json")

    summary = {
        "schema_version": 1,
        "status": "succeeded",
        "preflight": preflight,
        "reused_training_artifact": REUSE_EXPERIMENT,
        "warm_start_source": WARM_START_SOURCE,
        "training_iterations": training_iterations,
        "num_envs": num_envs,
        "checkpoint_count": len(checkpoints),
        "final_iteration": final_iteration,
        "final_success_rate_1s": points[-1]["success_rate_1s"],
        "final_success_rate_g1": points[-1]["success_rate_g1"],
        "best_success_rate_1s": max(float(point["success_rate_1s"] or 0.0) for point in points),
        "best_success_rate_g1": max(float(point["success_rate_g1"] or 0.0) for point in points),
        "train_supine_states": train_contract["supine_states"],
        "heldout_supine_states": heldout_contract["supine_states"],
        "episode_overlap": 0,
        "assistance_contract": (
            "disabled_train_and_evaluation_torso_shaped"
            if TORSO_SHAPED
            else "disabled_train_and_evaluation" if ZERO_ASSIST
            else "shared_scalar_threshold_decay" if CANONICAL
            else "fixed_bands_1.0_0.66_0.33_0.0" if ASSIST_BANDS else "threshold_gated_decay"
        ),
        "pose_contract": "fixed_canonical_supine" if CANONICAL else "walking_fall_cache",
        "final_checkpoint_sha256": _sha256(OUTPUT_ROOT / "model_final.pt"),
    }
    (OUTPUT_ROOT / "experiment-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
