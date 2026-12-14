#!/usr/bin/env python3
"""Render and compose the first provenance-checked walking-fall visual audit."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

OUTPUT_ROOT = Path("/outputs")
RAW_ROOT = OUTPUT_ROOT / "raw"
ISAACLAB_LAUNCHER = Path("/workspace/isaaclab/isaaclab.sh")
COLLECTOR = Path("/workspace/cyclotron/scripts/getup/build_fall_rollout_cache.py")
WALKING_POLICY = Path("/models/asimov1-locomotion-0818/policy.onnx")
SOURCE_ARCHIVE = Path("/inputs/fall-episodes.pt")
SELECTED_EPISODES = (0, 1, 2, 3, 16, 5)
RENDER_FPS = 2


def _run(command: list[str], environment: dict[str, str]) -> None:
    subprocess.run(command, cwd=OUTPUT_ROOT, env=environment, check=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "/workspace/cyclotron:/workspace/cyclotron/source/cyclotron"
    environment["ACCEPT_EULA"] = "Y"
    environment["OMNI_KIT_ACCEPT_EULA"] = "yes"

    probe_only = os.environ.get("EPSILON_FALL_AUDIT_PROBE") == "1"
    selected_episodes = (SELECTED_EPISODES[4],) if probe_only else SELECTED_EPISODES
    episode_manifests = []
    for episode_id in selected_episodes:
        episode_root = RAW_ROOT / f"episode-{episode_id:03d}"
        collector_command = [
            str(ISAACLAB_LAUNCHER),
            "-p",
            str(COLLECTOR),
            "--checkpoint",
            str(WALKING_POLICY),
            "--num_envs",
            "32",
            "--target_states",
            "32",
            "--max_rounds",
            "1",
            "--max_minutes",
            "25",
            "--warmup_s_min",
            "1.0",
            "--warmup_s_max",
            "4.0",
            "--round_timeout_s",
            "10.0",
            "--audit_archive",
            str(SOURCE_ARCHIVE),
            "--audit_episode_ids",
            str(episode_id),
            "--audit_fps",
            str(RENDER_FPS),
            "--audit_render_every_n_steps",
            "25",
            "--output_dir",
            str(episode_root),
            "--headless",
            "--enable_cameras",
            "--viz",
            "kit",
        ]
        if probe_only:
            collector_command.append("--audit_probe_only")
        _run(collector_command, environment)
        manifest_name = "audit-probe.json" if probe_only else "audit-manifest.json"
        episode_manifests.append(json.loads((episode_root / manifest_name).read_text()))

    if probe_only:
        probe = episode_manifests[0]
        first_frame = Path(probe["episodes"][0]["frame"])
        shutil.copyfile(first_frame, OUTPUT_ROOT / "probe.png")
        (OUTPUT_ROOT / "probe.json").write_text(json.dumps(probe, indent=2) + "\n")
        return

    manifest = episode_manifests[0] | {
        "episodes": [episode for item in episode_manifests for episode in item["episodes"]]
    }
    for episode in manifest["episodes"]:
        frame_dir = Path(episode["frames_dir"])
        frames = sorted(frame_dir.glob("frame-*.png"))
        if len(frames) != episode["frames"]:
            raise RuntimeError(
                f"episode {episode['episode_id']} wrote {len(frames)} frames; manifest says {episode['frames']}"
            )
        episode["frames_dir"] = str(frame_dir.relative_to(OUTPUT_ROOT))
        settled_image = Path(episode["settled_image"])
        episode["settled_image"] = str(settled_image.relative_to(OUTPUT_ROOT))
        episode["frame_sha256"] = {str(path.relative_to(OUTPUT_ROOT)): _sha256(path) for path in frames}
        episode["settled_image_sha256"] = _sha256(settled_image)

    visual_audit = manifest | {
        "status": "verified_frames",
        "render": {"width": 960, "height": 540, "fps": RENDER_FPS},
    }
    (OUTPUT_ROOT / "visual-audit.json").write_text(json.dumps(visual_audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
