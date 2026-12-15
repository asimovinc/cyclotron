#!/usr/bin/env python3
"""Render one held-out supine replay from the final Stage-I checkpoint."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

OUTPUT_ROOT = Path("/outputs")
ISAACLAB_LAUNCHER = Path("/workspace/isaaclab/isaaclab.sh")
EVALUATOR = Path("/workspace/cyclotron/scripts/getup/evaluate_supine_stage1.py")


def main() -> None:
    canonical = os.environ.get("EPSILON_SUPINE_CANONICAL") == "1"
    iteration = int(os.environ.get("EPSILON_REPLAY_ITER", "499"))
    if iteration == 499:
        checkpoint_source = Path("/experiment/model_final.pt")
        curriculum_source = Path("/experiment/curriculum_state_final.json")
    else:
        checkpoints = list(Path("/experiment/logs/rsl_rl").glob(f"**/model_{iteration}.pt"))
        curricula = list(Path("/experiment/logs/rsl_rl").glob(f"**/curriculum_state_{iteration}.json"))
        if len(checkpoints) != 1 or len(curricula) != 1:
            raise RuntimeError(
                f"expected one checkpoint and curriculum state for iteration {iteration}, "
                f"found checkpoints={checkpoints}, curricula={curricula}"
            )
        checkpoint_source, curriculum_source = checkpoints[0], curricula[0]
    checkpoint = OUTPUT_ROOT / "replay" / f"model_{iteration}.pt"
    frames = OUTPUT_ROOT / "frames"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint_source, checkpoint)
    shutil.copyfile(curriculum_source, checkpoint.parent / f"curriculum_state_{iteration}.json")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "/workspace/cyclotron:/workspace/cyclotron/source/cyclotron"
    if canonical:
        environment.pop("ASIMOV_GETUP_CACHE", None)
    else:
        environment["ASIMOV_GETUP_CACHE"] = "/inputs/fallen-heldout.pt"
    environment["ACCEPT_EULA"] = "Y"
    environment["OMNI_KIT_ACCEPT_EULA"] = "yes"
    subprocess.run(
        [
            str(ISAACLAB_LAUNCHER),
            "-p",
            str(EVALUATOR),
            "--task",
            "Asimov1-GetUp-Supine-Canonical-Play-v0" if canonical else "Asimov1-GetUp-Supine-Stage1-Play-v0",
            "--checkpoint",
            str(checkpoint),
            "--num_envs",
            "1",
            "--output_dir",
            str(OUTPUT_ROOT / "metrics"),
            "--render_dir",
            str(frames),
            "--headless",
            "--enable_cameras",
            "--viz",
            "kit",
        ],
        cwd=OUTPUT_ROOT,
        env=environment,
        check=True,
    )
    shutil.copyfile(OUTPUT_ROOT / "metrics" / "metrics.json", OUTPUT_ROOT / "replay-metrics.json")
    shutil.copyfile(OUTPUT_ROOT / "metrics" / "contact-timeline.json", OUTPUT_ROOT / "contact-timeline.json")
    subprocess.run(
        ["tar", "-cf", str(OUTPUT_ROOT / "supine-heldout-final-failure-frames.tar"), "frames"],
        cwd=OUTPUT_ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
