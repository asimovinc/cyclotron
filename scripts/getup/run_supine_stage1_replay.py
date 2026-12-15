#!/usr/bin/env python3
"""Render one held-out supine replay from the final Stage-I checkpoint."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

OUTPUT_ROOT = Path("/outputs")
CHECKPOINT_SOURCE = Path("/experiment/model_final.pt")
CURRICULUM_SOURCE = Path("/experiment/curriculum_state_final.json")
CHECKPOINT = OUTPUT_ROOT / "replay" / "model_499.pt"
ISAACLAB_LAUNCHER = Path("/workspace/isaaclab/isaaclab.sh")
EVALUATOR = Path("/workspace/cyclotron/scripts/getup/evaluate_supine_stage1.py")


def main() -> None:
    frames = OUTPUT_ROOT / "frames"
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CHECKPOINT_SOURCE, CHECKPOINT)
    shutil.copyfile(CURRICULUM_SOURCE, CHECKPOINT.parent / "curriculum_state_499.json")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "/workspace/cyclotron:/workspace/cyclotron/source/cyclotron"
    environment["ASIMOV_GETUP_CACHE"] = "/inputs/fallen-heldout.pt"
    environment["ACCEPT_EULA"] = "Y"
    environment["OMNI_KIT_ACCEPT_EULA"] = "yes"
    subprocess.run(
        [
            str(ISAACLAB_LAUNCHER),
            "-p",
            str(EVALUATOR),
            "--task",
            "Asimov1-GetUp-Supine-Stage1-Play-v0",
            "--checkpoint",
            str(CHECKPOINT),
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
    subprocess.run(
        ["tar", "-cf", str(OUTPUT_ROOT / "supine-heldout-final-failure-frames.tar"), "frames"],
        cwd=OUTPUT_ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
