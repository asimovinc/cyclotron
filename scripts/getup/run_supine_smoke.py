#!/usr/bin/env python3
"""Run the one-iteration supine teaching task and publish bounded smoke artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

OUTPUT_ROOT = Path("/outputs")
ISAACLAB_LAUNCHER = Path("/workspace/isaaclab/isaaclab.sh")
TRAIN_SCRIPT = Path("/workspace/cyclotron/scripts/rsl_rl/train.py")
TASK = "Asimov1-GetUp-Supine-Smoke-v0"
# The first Broker-governed proof fits beside the workstation's protected services.
# Its measured peak is the evidence used to size the documented 128-env follow-up.
NUM_ENVS = 32
MAX_ITERATIONS = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/cyclotron/source/cyclotron"
    env["ACCEPT_EULA"] = "Y"
    env["OMNI_KIT_ACCEPT_EULA"] = "yes"
    command = [
        str(ISAACLAB_LAUNCHER),
        "-p",
        str(TRAIN_SCRIPT),
        "--task",
        TASK,
        "--num_envs",
        str(NUM_ENVS),
        "--headless",
        "--max_iterations",
        str(MAX_ITERATIONS),
    ]

    started = time.monotonic()
    subprocess.run(command, cwd=OUTPUT_ROOT, env=env, check=True)
    elapsed_seconds = time.monotonic() - started

    run_dirs = sorted((OUTPUT_ROOT / "logs" / "rsl_rl" / "asimov1_getup").glob("*_ppo"))
    if not run_dirs:
        raise RuntimeError("training completed without an asimov1_getup run directory")
    run_dir = run_dirs[-1]
    checkpoints = sorted(run_dir.glob("model_*.pt"), key=lambda path: path.stat().st_mtime)
    if not checkpoints:
        raise RuntimeError(f"training completed without a checkpoint in {run_dir}")

    checkpoint = checkpoints[-1]
    published_checkpoint = OUTPUT_ROOT / "model_smoke.pt"
    shutil.copy2(checkpoint, published_checkpoint)
    result = {
        "schema_version": 1,
        "task": TASK,
        "num_envs": NUM_ENVS,
        "max_iterations": MAX_ITERATIONS,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "run_dir": str(run_dir.relative_to(OUTPUT_ROOT)),
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": _sha256(published_checkpoint),
        "checkpoint_bytes": published_checkpoint.stat().st_size,
    }
    (OUTPUT_ROOT / "smoke-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
