#!/usr/bin/env python3
"""Collect the first 256 unique walking-induced get-up reset poses."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

OUTPUT_ROOT = Path("/outputs")
ISAACLAB_LAUNCHER = Path("/workspace/isaaclab/isaaclab.sh")
COLLECTOR = Path("/workspace/cyclotron/scripts/getup/build_fall_rollout_cache.py")
WALKING_POLICY = Path("/models/asimov1-locomotion-0818/policy.onnx")


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "/workspace/cyclotron/source/cyclotron"
    environment["ACCEPT_EULA"] = "Y"
    environment["OMNI_KIT_ACCEPT_EULA"] = "yes"
    command = [
        str(ISAACLAB_LAUNCHER),
        "-p",
        str(COLLECTOR),
        "--checkpoint",
        str(WALKING_POLICY),
        "--num_envs",
        "32",
        "--target_states",
        "256",
        "--max_rounds",
        "12",
        "--max_minutes",
        "10",
        "--warmup_s_min",
        "1.0",
        "--warmup_s_max",
        "4.0",
        "--round_timeout_s",
        "10.0",
        "--output_dir",
        str(OUTPUT_ROOT),
        "--headless",
    ]
    subprocess.run(command, cwd=OUTPUT_ROOT, env=environment, check=True)


if __name__ == "__main__":
    main()
