#!/usr/bin/env python3
"""Compose verified fall-audit PNG sequences into a six-panel MP4 and contact sheet."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--manifest", required=True)
parser.add_argument("--video", required=True)
parser.add_argument("--contact-sheet", required=True)
parser.add_argument("--receipt", required=True)
args = parser.parse_args()

FAMILIES = ("forward", "backward", "left", "right", "diagonal", "turn")
CATEGORIES = ("supine", "prone", "kneeling")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), size=size)


def _fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "black")
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def _verify_sources(root: Path, episodes: list[dict]) -> dict[str, list[Path]]:
    frames_by_family = {}
    for episode in episodes:
        frames = sorted((root / episode["frames_dir"]).glob("frame-*.png"))
        recorded = episode["frame_sha256"]
        if len(frames) != episode["frames"]:
            raise RuntimeError(f"episode {episode['episode_id']} frame count changed after GPU verification")
        for frame in frames:
            relative = str(frame.relative_to(root))
            if _sha256(frame) != recorded[relative]:
                raise RuntimeError(f"verified frame changed before composition: {relative}")
        frames_by_family[episode["command_family"]] = frames
    missing = [family for family in FAMILIES if family not in frames_by_family]
    if missing:
        raise RuntimeError(f"visual audit lacks command families: {missing}")
    return frames_by_family


def _compose_video(root: Path, episodes: list[dict], output: Path, fps: int) -> int:
    frames_by_family = _verify_sources(root, episodes)
    episode_by_family = {episode["command_family"]: episode for episode in episodes}
    frame_count = max(len(frames) for frames in frames_by_family.values())
    tile_size = (640, 540)

    with tempfile.TemporaryDirectory(prefix="cyclotron-fall-audit-") as temporary:
        frame_root = Path(temporary)
        for frame_index in range(frame_count):
            canvas = Image.new("RGB", (1920, 1080), "black")
            for index, family in enumerate(FAMILIES):
                frames = frames_by_family[family]
                source = frames[min(frame_index, len(frames) - 1)]
                tile = _fit(Image.open(source), tile_size)
                draw = ImageDraw.Draw(tile, "RGBA")
                episode = episode_by_family[family]
                title = f"{index + 1}. {family.upper()} | episode {episode['episode_id']}"
                draw.rectangle((0, 500, 640, 540), fill=(0, 0, 0, 190))
                draw.text((14, 506), title, font=_font(20, bold=True), fill="white")
                x = (index % 3) * 640
                y = (index // 3) * 540
                canvas.paste(tile, (x, y))
            canvas.save(frame_root / f"frame-{frame_index:05d}.png")

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("host ffmpeg is required for visual-audit composition")
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(fps),
                "-i",
                str(frame_root / "frame-%05d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(output),
            ],
            check=True,
        )
    return frame_count


def _compose_contact_sheet(root: Path, episodes: list[dict], output: Path) -> None:
    by_category = {}
    for episode in episodes:
        by_category.setdefault(episode["category"], episode)
    missing = [category for category in CATEGORIES if category not in by_category]
    if missing:
        raise RuntimeError(f"visual audit lacks contact-sheet categories: {missing}")

    canvas = Image.new("RGB", (1920, 720), "black")
    for index, category in enumerate(CATEGORIES):
        episode = by_category[category]
        image_path = root / episode["settled_image"]
        if _sha256(image_path) != episode["settled_image_sha256"]:
            raise RuntimeError(f"settled image changed before composition: {image_path}")
        tile = _fit(Image.open(image_path), (640, 720))
        draw = ImageDraw.Draw(tile, "RGBA")
        draw.rectangle((0, 0, 640, 92), fill=(0, 0, 0, 190))
        draw.text((18, 14), f"{category.upper()} | episode {episode['episode_id']}", font=_font(26, True), fill="white")
        detail = f"{episode['command_family']} | {episode['disturbance']} | {episode['split']}"
        draw.text((18, 53), detail, font=_font(18), fill=(220, 220, 220))
        canvas.paste(tile, (index * 640, 0))
    canvas.save(output)


def main() -> None:
    manifest_path = Path(args.manifest).resolve()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "verified_frames":
        raise RuntimeError(f"GPU manifest is not verified: {manifest.get('status')}")

    video_path = Path(args.video).resolve()
    contact_path = Path(args.contact_sheet).resolve()
    frame_count = _compose_video(root, manifest["episodes"], video_path, manifest["render"]["fps"])
    _compose_contact_sheet(root, manifest["episodes"], contact_path)

    receipt = {
        "schema_version": 1,
        "status": "verified",
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": _sha256(manifest_path),
        "video": {
            "path": str(video_path),
            "sha256": _sha256(video_path),
            "width": 1920,
            "height": 1080,
            "fps": manifest["render"]["fps"],
            "frames": frame_count,
        },
        "contact_sheet": {
            "path": str(contact_path),
            "sha256": _sha256(contact_path),
            "width": 1920,
            "height": 720,
        },
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
