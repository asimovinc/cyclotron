"""scripts/retarget_motion.py derives each joint's angle mapping between two versions of a robot model."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "retarget_motion.py"
spec = importlib.util.spec_from_file_location("retarget_motion", _SCRIPT)
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)

# An upper arm, an elbow and a forearm ending at a wrist. The second version moves the elbow's zero: its frame is
# pitched by 0.5 rad and the forearm leaves along x, where the first's leaves 0.5 rad lower.
ARM = """\
<robot name="arm">
  <link name="upper"/><link name="fore"/><link name="hand"/>
  <joint name="elbow_joint" type="revolute">
    <origin xyz="0 0 -0.2" rpy="0 {pitch} 0"/><parent link="upper"/><child link="fore"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="0.5" effort="1" velocity="1"/>
  </joint>
  <joint name="{wrist}" type="revolute">
    <origin xyz="{wrist_xyz}"/><parent link="fore"/><child link="hand"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>
"""


def _write(tmp_path, name, **fields):
    path = tmp_path / name
    path.write_text(ARM.format(**fields))
    return rm.Model(str(path))


def test_identical_frames_map_one_to_one(tmp_path):
    a = _write(tmp_path, "a.urdf", pitch=0, wrist="wrist_joint", wrist_xyz="0.1 0 0")
    assert rm.derive_mapping(a, a, "elbow_joint", 1.0)[:2] == (1.0, 0.0)


def test_a_moved_zero_is_solved_from_the_next_joint(tmp_path):
    # Old: the forearm leaves 0.5 rad below the elbow frame's x, so it points 0.5 + q below the upper arm's x.
    old_xyz = f"{0.1 * math.cos(0.5)} 0 {-0.1 * math.sin(0.5)}"
    old = _write(tmp_path, "old.urdf", pitch=0, wrist="wrist_joint", wrist_xyz=old_xyz)
    # New: the elbow frame is pitched 0.8 rad and the forearm leaves along its x: 0.8 + q' below. Same arm: q' = q - 0.3.
    new = _write(tmp_path, "new.urdf", pitch=0.8, wrist="wrist_joint", wrist_xyz="0.1 0 0")
    sign, offset, how = rm.derive_mapping(old, new, "elbow_joint", 1.0)
    assert sign == 1.0 and offset == pytest.approx(-0.3, abs=1e-3)
    assert "solved" in how


def test_an_unmatched_joint_is_refused_unless_assumed(tmp_path):
    old = _write(tmp_path, "old2.urdf", pitch=0, wrist="tip_joint", wrist_xyz="0.1 0 0")
    new = _write(tmp_path, "new2.urdf", pitch=0.3, wrist="other_joint", wrist_xyz="0.1 0 0")
    with pytest.raises(SystemExit, match="ASSUMED"):
        rm.derive_mapping(old, new, "elbow_joint", 1.0)
