"""The robot's hardware parameters come from the robot model (its urdf and motors.yaml), and nowhere else."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from cyclotron import hardware_model as hm

MOTORS = """\
motors:
  BIG:
    armature: 0.1
    peak_torque: 90.0
    rated_torque: 30.0
    max_velocity: 4.0
    friction: 0.2
  SMALL:
    armature: 0.02
    peak_torque: 36.0
    rated_torque: 12.0
    max_velocity: 9.3
    friction: 0.4
"""

# A base, one hip pitched about y, and a foot whose box collision sits 0.5 m below the hip.
URDF = """\
<robot name="toy">
  <link name="base"/>
  <link name="leg"/>
  <link name="foot">
    <collision><origin xyz="0 0 -0.5"/><geometry><box size="0.2 0.1 0.02"/></geometry></collision>
  </link>
  <link name="head"/>
  <link name="finger"/>
  <joint name="hip_joint" type="revolute" motor="BIG">
    <origin xyz="0 0 -0.1"/><parent link="base"/><child link="leg"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="45" velocity="3.98"/>
  </joint>
  <joint name="ankle_joint" type="fixed">
    <parent link="leg"/><child link="foot"/>
  </joint>
  <joint name="neck_joint" type="revolute" motor="SMALL">
    <parent link="base"/><child link="head"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="12" velocity="9.32"/>
  </joint>
  <joint name="finger_joint" type="revolute">
    <parent link="head"/><child link="finger"/><mimic joint="neck_joint"/>
    <limit lower="-1" upper="1" effort="0" velocity="0"/>
  </joint>
</robot>
"""


def _model(tmp_path, urdf=URDF, motors=MOTORS):
    (tmp_path / "urdf").mkdir(exist_ok=True)
    (tmp_path / "urdf" / "robot.urdf").write_text(urdf)
    if motors is not None:
        (tmp_path / "motors.yaml").write_text(motors)
    return str(tmp_path / "urdf" / "robot.urdf")


def _group(*exprs, **fields):
    return SimpleNamespace(joint_names_expr=list(exprs), armature=None, friction=None, **fields)


def _robot(urdf, actuators, joint_pos=None):
    return SimpleNamespace(
        spawn=SimpleNamespace(asset_path=urdf),
        actuators=actuators,
        init_state=SimpleNamespace(pos=(1.0, 2.0, 99.0), joint_pos=joint_pos or {}),
    )


def test_motors_path_is_next_to_the_urdf_folder(tmp_path):
    urdf = _model(tmp_path)
    assert hm.motors_path(urdf) == str((tmp_path / "motors.yaml").resolve())


def test_model_dir_follows_the_environment_variable(tmp_path, monkeypatch):
    monkeypatch.setenv(hm.MODEL_DIR_VARIABLE, str(tmp_path))
    assert hm.urdf_path() == str(tmp_path / "urdf" / "asimov_1_25dof.urdf")
    monkeypatch.delenv(hm.MODEL_DIR_VARIABLE)
    assert hm.model_dir() == hm.DEFAULT_MODEL_DIR


def test_each_actuated_joint_gets_its_motor(tmp_path):
    motors = hm.joint_motors(_model(tmp_path))
    # The fixed joint and the mimic joint have no motor of their own.
    assert set(motors) == {"hip_joint", "neck_joint"}
    assert motors["hip_joint"] == hm.Motor(0.1, 90.0, 30.0, 4.0, 0.2)
    assert motors["neck_joint"].armature == 0.02


@pytest.mark.parametrize(
    "motors, message",
    [
        (MOTORS.replace("    friction: 0.2\n", ""), "missing ['friction']"),
        (MOTORS.replace("friction: 0.2", "friction: 0.2\n    kp: 5"), "unknown ['kp']"),
        (MOTORS.replace("armature: 0.1", "armature: -0.1"), "not a non-negative number ['armature']"),
        (MOTORS.replace("armature: 0.1", "armature: lots"), "not a non-negative number ['armature']"),
        ("parts: {}", "no 'motors:' mapping"),
    ],
)
def test_malformed_motors_yaml_is_refused(tmp_path, motors, message):
    with pytest.raises(hm.HardwareModelError, match=message.replace("[", r"\[").replace("]", r"\]")):
        hm.joint_motors(_model(tmp_path, motors=motors))


def test_a_joint_without_a_known_motor_is_refused(tmp_path):
    with pytest.raises(hm.HardwareModelError, match="hip_joint names no motor"):
        hm.joint_motors(_model(tmp_path, urdf=URDF.replace(' motor="BIG"', "")))
    with pytest.raises(hm.HardwareModelError, match="hip_joint's motor HUGE isn't in"):
        hm.joint_motors(_model(tmp_path, urdf=URDF.replace('motor="BIG"', 'motor="HUGE"')))


def test_missing_model_files_say_where_to_point(tmp_path):
    with pytest.raises(hm.HardwareModelError, match=hm.MODEL_DIR_VARIABLE):
        hm.load_urdf_joints(str(tmp_path / "urdf" / "nothing.urdf"))
    with pytest.raises(hm.HardwareModelError, match="No motors.yaml"):
        hm.joint_motors(_model(tmp_path, motors=None))


def test_apply_fills_armature_friction_and_spawn_height(tmp_path):
    urdf = _model(tmp_path)
    hip, neck = _group("hip_.*"), _group("neck_joint")
    robot = _robot(urdf, {"hip": hip, "neck": neck})
    hm.apply(robot, foot_links=["foot"], spawn_clearance=0.02)
    assert hip.armature == {"hip_joint": 0.1} and hip.friction == {"hip_joint": 0.2}
    assert neck.armature == {"neck_joint": 0.02} and neck.friction == {"neck_joint": 0.4}
    # Sole: 0.1 (hip) + 0.5 (foot) + 0.01 (half the box) below the root, plus the clearance; x and y are kept.
    assert robot.init_state.pos == pytest.approx((1.0, 2.0, 0.63))


def test_spawn_height_follows_the_default_pose(tmp_path):
    urdf = _model(tmp_path)
    robot = _robot(urdf, {"all": _group(".*")}, joint_pos={"hip_.*": 0.5})
    hm.apply(robot, foot_links=["foot"], spawn_clearance=0.0)
    # Pitched 0.5 rad about y on a 0.5 m leg, the box's lowest corner is its front edge's bottom.
    c, s = math.cos(0.5), math.sin(0.5)
    lowest = 0.1 + 0.5 * c + 0.01 * c + 0.1 * s
    assert robot.init_state.pos[2] == pytest.approx(lowest)


def test_apply_refuses_hardcoded_limits_and_uncovered_joints(tmp_path):
    urdf = _model(tmp_path)
    with pytest.raises(hm.HardwareModelError, match=r"sets \['actuator_effort_limit'\]"):
        hm.apply(
            _robot(urdf, {"hip": _group("hip_joint", actuator_effort_limit=45.0), "neck": _group("neck_joint")}),
            ["foot"],
            0.0,
        )
    with pytest.raises(hm.HardwareModelError, match=r"no actuator group drives \['neck_joint'\]"):
        hm.apply(_robot(urdf, {"hip": _group("hip_joint")}), ["foot"], 0.0)
    with pytest.raises(hm.HardwareModelError, match="drives none of the urdf's joints"):
        hm.apply(_robot(urdf, {"all": _group(".*"), "wrist": _group("wrist_joint")}), ["foot"], 0.0)
    with pytest.raises(hm.HardwareModelError, match="is in actuator groups"):
        hm.apply(_robot(urdf, {"all": _group(".*"), "hip": _group("hip_joint")}), ["foot"], 0.0)


def test_apply_runs_each_groups_hardware_check(tmp_path):
    urdf = _model(tmp_path)
    seen = {}

    def check(joints):
        seen.update(joints)
        raise hm.HardwareModelError("not my robot")

    group = _group(".*", check_hardware=check)
    with pytest.raises(hm.HardwareModelError, match="actuator group all: not my robot"):
        hm.apply(_robot(urdf, {"all": group}), ["foot"], 0.0)
    assert seen["hip_joint"].xyz == (0.0, 0.0, -0.1) and seen["hip_joint"].effort == 45.0


def test_joint_values_resolve_like_isaac_lab():
    assert hm.resolve_joint_values({"a_.*": 1.0, "b": 2.0}, ["a_x", "b", "c"]) == {"a_x": 1.0, "b": 2.0, "c": 0.0}
    with pytest.raises(hm.HardwareModelError, match="more than one"):
        hm.resolve_joint_values({"a.*": 1.0, ".*x": 2.0}, ["a_x"])


IMU_URDF = """\
<robot name="imu">
  <link name="pelvis"/>
  <link name="torso"/>
  <link name="board"/>
  <link name="imu_link"/>
  <link name="foot">
    <collision><origin xyz="-0.03 0 -0.02"/><geometry><box size="0.02 0.04 0.02"/></geometry></collision>
    <collision><origin xyz="0.1 0 -0.02"/><geometry><box size="0.04 0.06 0.02"/></geometry></collision>
  </link>
  <joint name="waist" type="revolute">
    <parent link="pelvis"/><child link="torso"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
  <joint name="board_joint" type="fixed">
    <origin xyz="0 0 0.1" rpy="0 0 1.5707963267948966"/><parent link="torso"/><child link="board"/>
  </joint>
  <joint name="imu_joint" type="fixed">
    <origin xyz="0 0 0.01"/><parent link="board"/><child link="imu_link"/>
  </joint>
  <joint name="ankle" type="fixed"><parent link="pelvis"/><child link="foot"/></joint>
</robot>
"""


def test_imu_mount_is_the_moving_link_its_fixed_joints_weld_it_to(tmp_path):
    urdf = _model(tmp_path, urdf=IMU_URDF)
    body, (x, y, z, w) = hm.imu_mount(urdf)
    # Merged through board into torso, turned 90 degrees about z there.
    assert body == "torso"
    assert (x, y, z, w) == pytest.approx((0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)))
    with pytest.raises(hm.HardwareModelError, match="no link imu_link"):
        hm.imu_mount(_model(tmp_path, urdf=URDF))


def test_sole_point_is_the_bottom_centre_of_the_foot_collision_boxes(tmp_path):
    urdf = _model(tmp_path, urdf=IMU_URDF)
    # Boxes span x -0.04..0.12, y -0.03..0.03, bottom at z -0.03.
    assert hm.sole_point(urdf, "foot") == pytest.approx((0.04, 0.0, -0.03))
    with pytest.raises(hm.HardwareModelError, match="no collision geometry"):
        hm.sole_point(urdf, "torso")
