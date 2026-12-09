"""The robot's hardware parameters, read from the robot model: its urdf and the ``motors.yaml`` next to it.

cyclotron holds no hardware parameters. The robot model folder (``ASIMOV_1_MODEL_DIR``: asimov-1's ``sim-model/``, or
the hardware repository's ``projects/asimov-1/sim/``) is their only source::

    urdf/asimov_1_25dof.urdf   links, inertia, joints and their limits; each actuated joint names its motor
                               (``<joint ... motor="EC-A4310-P2-36">``)
    motors.yaml                each motor's specs at the joint: armature, peak and rated torque, max velocity, friction

What the simulation takes from where:

* joint position, effort and velocity limits: the urdf's ``<limit>``. The actuator configs leave every limit unset, so
  Isaac Lab keeps the urdf's: the solver's joint limits, and the effort an explicit actuator model clips its torque to.
  :func:`apply` refuses an actuator config that sets one.
* armature and Coulomb friction: ``motors.yaml``, by each joint's motor (a urdf has no field for them). :func:`apply`
  writes them into each actuator group's config, per joint.
* the height the robot spawns at: the urdf's kinematics and foot collision geometry at the default joint pose, plus a
  clearance the task chooses.

Everything else in the actuator configs (PD gains, delays) is the controller the policy is trained for, not hardware.

Plain Python with no Isaac Lab imports, so it can run without Isaac Sim and in tests.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import os
import re
from pathlib import Path
from xml.etree import ElementTree

import yaml

MODEL_DIR_VARIABLE = "ASIMOV_1_MODEL_DIR"
# Where the asimov-1 submodule keeps the model: ASIMOV_1_MODEL_DIR's default.
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[3] / "third_party" / "asimov-1" / "sim-model"
# The urdf and the motor specs, in the model folder.
URDF_FILEPATH = os.path.join("urdf", "asimov_1_25dof.urdf")
MOTORS_FILENAME = "motors.yaml"

# Every motor in motors.yaml has exactly these specs (SI units, at the joint).
MOTOR_FIELDS = ("armature", "peak_torque", "rated_torque", "max_velocity", "friction")

# Actuator config fields that would replace the urdf's joint limits. Isaac Lab 3 names first, then the 2.x aliases.
LIMIT_FIELDS = (
    "actuator_effort_limit",
    "joint_effort_limit",
    "actuator_velocity_limit",
    "joint_velocity_limit",
    "effort_limit",
    "effort_limit_sim",
    "velocity_limit",
    "velocity_limit_sim",
)


class HardwareModelError(ValueError):
    """The robot model is missing, malformed, or disagrees with the task's config; the message says how."""


@dataclasses.dataclass(frozen=True)
class Motor:
    """A motor's specs at the joint (after the gearbox), as ``motors.yaml`` lists them."""

    armature: float  # kg·m², reflected rotor inertia
    peak_torque: float  # N·m
    rated_torque: float  # N·m
    max_velocity: float  # rad/s
    friction: float  # N·m, Coulomb friction


@dataclasses.dataclass(frozen=True)
class Joint:
    """A urdf joint, with what cyclotron reads from it."""

    name: str
    type: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    motor: str | None
    mimic: str | None
    lower: float | None
    upper: float | None
    effort: float | None
    velocity: float | None

    @property
    def actuated(self) -> bool:
        """Whether a motor drives this joint: it moves, and doesn't follow another joint (``<mimic>``)."""
        return self.type != "fixed" and self.mimic is None


# --- paths


def model_dir() -> Path:
    """The robot model folder: ``ASIMOV_1_MODEL_DIR``, else the asimov-1 submodule's ``sim-model/``."""
    return Path(os.environ.get(MODEL_DIR_VARIABLE, DEFAULT_MODEL_DIR)).expanduser()


def urdf_path() -> str:
    """The urdf the robot loads, in the robot model folder."""
    return str(model_dir() / URDF_FILEPATH)


def motors_path(urdf: str) -> str:
    """The ``motors.yaml`` of the robot model ``urdf`` belongs to: in its model folder, the parent of ``urdf/``."""
    return str(Path(urdf).resolve().parent.parent / MOTORS_FILENAME)


# --- reading


def _floats(text: str | None, count: int, default: float, where: str) -> tuple[float, ...]:
    if text is None:
        return (default,) * count
    try:
        values = tuple(float(v) for v in text.split())
    except ValueError:
        values = ()
    if len(values) != count:
        raise HardwareModelError(f"{where}: expected {count} numbers, got {text!r}")
    return values


def load_urdf_joints(urdf: str) -> dict[str, Joint]:
    """The urdf's joints by name, in the urdf's order."""
    if not os.path.isfile(urdf):
        raise HardwareModelError(
            f"No urdf at {urdf}. Set {MODEL_DIR_VARIABLE} to the robot model folder (the one holding"
            f" {URDF_FILEPATH} and {MOTORS_FILENAME})."
        )
    try:
        root = ElementTree.parse(urdf).getroot()
    except ElementTree.ParseError as error:
        raise HardwareModelError(f"{urdf} isn't valid XML: {error}") from error
    joints = {}
    for element in root.findall("joint"):
        name = element.get("name")
        where = f"{urdf}, joint {name}"
        origin, axis, limit = element.find("origin"), element.find("axis"), element.find("limit")
        mimic = element.find("mimic")

        def limit_value(key: str) -> float | None:
            value = limit.get(key) if limit is not None else None
            return float(value) if value is not None else None

        joints[name] = Joint(
            name=name,
            type=element.get("type"),
            parent=element.find("parent").get("link"),
            child=element.find("child").get("link"),
            xyz=_floats(origin.get("xyz") if origin is not None else None, 3, 0.0, f"{where} origin xyz"),
            rpy=_floats(origin.get("rpy") if origin is not None else None, 3, 0.0, f"{where} origin rpy"),
            axis=_floats(axis.get("xyz"), 3, 0.0, f"{where} axis") if axis is not None else (1.0, 0.0, 0.0),
            motor=element.get("motor"),
            mimic=mimic.get("joint") if mimic is not None else None,
            lower=limit_value("lower"),
            upper=limit_value("upper"),
            effort=limit_value("effort"),
            velocity=limit_value("velocity"),
        )
    return joints


def load_motors(path: str) -> dict[str, Motor]:
    """The motors of ``motors.yaml`` by part number. Raises ``HardwareModelError`` unless each lists exactly
    ``MOTOR_FIELDS``, as non-negative numbers."""
    if not os.path.isfile(path):
        raise HardwareModelError(f"No {MOTORS_FILENAME} at {path}: the robot model folder must hold the motor specs.")
    with open(path) as f:
        data = yaml.safe_load(f)
    motors = data.get("motors") if isinstance(data, dict) else None
    if not isinstance(motors, dict) or not motors:
        raise HardwareModelError(f"{path} has no 'motors:' mapping of part numbers to specs")
    out, problems = {}, []
    for part, specs in motors.items():
        if not isinstance(specs, dict):
            problems.append(f"{part}: not a mapping of specs")
            continue
        missing = [k for k in MOTOR_FIELDS if k not in specs]
        unknown = sorted(set(specs) - set(MOTOR_FIELDS))
        bad = [
            k
            for k in MOTOR_FIELDS
            if k in specs
            and (isinstance(specs[k], bool) or not isinstance(specs[k], (int, float)) or not specs[k] >= 0)
        ]
        if missing or unknown or bad:
            problems.append(
                f"{part}:"
                + (f" missing {missing}" if missing else "")
                + (f" unknown {unknown}" if unknown else "")
                + (f" not a non-negative number {bad}" if bad else "")
            )
            continue
        out[str(part)] = Motor(**{k: float(specs[k]) for k in MOTOR_FIELDS})
    if problems:
        raise HardwareModelError(f"{path}: " + "; ".join(problems))
    return out


def joint_motors(urdf: str, motors: str | None = None) -> dict[str, Motor]:
    """Each actuated joint of ``urdf`` with its motor's specs from ``motors`` (by default the model's
    ``motors.yaml``). Raises ``HardwareModelError`` when a joint names no motor or one ``motors.yaml`` doesn't list."""
    motors = motors or motors_path(urdf)
    specs = load_motors(motors)
    out, problems = {}, []
    for joint in load_urdf_joints(urdf).values():
        if not joint.actuated:
            continue
        if joint.motor is None:
            problems.append(f'{joint.name} names no motor (motor="<part number>")')
        elif joint.motor not in specs:
            problems.append(f"{joint.name}'s motor {joint.motor} isn't in {motors}")
        else:
            out[joint.name] = specs[joint.motor]
    if problems:
        raise HardwareModelError(f"{urdf}: " + "; ".join(problems))
    return out


# --- kinematics


def _rotation(axis: tuple[float, ...], angle: float) -> list[list[float]]:
    norm = math.sqrt(sum(a * a for a in axis))
    x, y, z = (a / norm for a in axis)
    c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]


def _rpy(r: float, p: float, y: float) -> list[list[float]]:
    rx, ry, rz = _rotation((1, 0, 0), r), _rotation((0, 1, 0), p), _rotation((0, 0, 1), y)
    return _matmul(rz, _matmul(ry, rx))


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def _transform(rotation, translation) -> list[list[float]]:
    return [[*rotation[i], translation[i]] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]


def _origin_transform(element) -> list[list[float]]:
    origin = element.find("origin")
    xyz = _floats(origin.get("xyz") if origin is not None else None, 3, 0.0, "origin xyz")
    rpy = _floats(origin.get("rpy") if origin is not None else None, 3, 0.0, "origin rpy")
    return _transform(_rpy(*rpy), xyz)


def resolve_joint_values(values: dict[str, float], names) -> dict[str, float]:
    """``{regex: value}`` as Isaac Lab resolves it for the joints ``names``: each joint takes the value of the one
    expression that matches it, 0 when none does."""
    out = {}
    for name in names:
        matches = [expr for expr in values if re.fullmatch(expr, name)]
        if len(matches) > 1:
            raise HardwareModelError(f"joint {name} matches more than one of {matches}")
        out[name] = float(values[matches[0]]) if matches else 0.0
    return out


def lowest_point(urdf: str, joint_pos: dict[str, float], links) -> float:
    """The height, in the root link's frame, of the lowest point of ``links``' collision geometry (spheres, boxes and
    cylinders) with the joints at ``joint_pos`` (radians by joint name; 0 for the others)."""
    root = ElementTree.parse(urdf).getroot()
    joint_of = {j.find("child").get("link"): j for j in root.findall("joint")}
    link_elements = {link.get("name"): link for link in root.findall("link")}

    def world(link: str):
        if link not in joint_of:
            return _transform(_rpy(0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        joint = joint_of[link]
        frame = _matmul(world(joint.find("parent").get("link")), _origin_transform(joint))
        if joint.get("type") in ("revolute", "continuous"):
            axis_element = joint.find("axis")  # the urdf default is x
            axis = _floats(axis_element.get("xyz"), 3, 0.0, "axis") if axis_element is not None else (1.0, 0.0, 0.0)
            angle = joint_pos.get(joint.get("name"), 0.0)
            frame = _matmul(frame, _transform(_rotation(axis, angle), (0.0, 0.0, 0.0)))
        return frame

    lowest = math.inf
    for link in links:
        if link not in link_elements:
            raise HardwareModelError(f"{urdf} has no link {link}")
        collisions = link_elements[link].findall("collision")
        if not collisions:
            raise HardwareModelError(f"{urdf}: link {link} has no collision geometry")
        frame = world(link)
        for collision in collisions:
            pose = _matmul(frame, _origin_transform(collision))
            shape = collision.find("geometry")[0]
            if shape.tag == "sphere":
                lowest = min(lowest, pose[2][3] - float(shape.get("radius")))
            elif shape.tag == "box":
                half = [float(v) / 2.0 for v in shape.get("size").split()]
                for signs in itertools.product((-1.0, 1.0), repeat=3):
                    corner = [s * h for s, h in zip(signs, half)]
                    lowest = min(lowest, sum(pose[2][i] * corner[i] for i in range(3)) + pose[2][3])
            elif shape.tag == "cylinder":
                radius, half_length = float(shape.get("radius")), float(shape.get("length")) / 2.0
                # Lowest point of a cylinder along its z axis: an end cap's rim.
                axis_z = pose[2][2]
                rim = radius * math.sqrt(max(0.0, 1.0 - axis_z * axis_z))
                lowest = min(lowest, pose[2][3] - abs(axis_z) * half_length - rim)
            else:
                raise HardwareModelError(
                    f"{urdf}: link {link} has {shape.tag} collision geometry; only spheres, boxes and cylinders are"
                    " supported for the spawn height"
                )
    return lowest


# --- applying to a config


def _group_joints(cfg, names) -> list[str]:
    return [name for name in names if any(re.fullmatch(expr, name) for expr in cfg.joint_names_expr)]


def apply(robot_cfg, foot_links, spawn_clearance: float) -> None:
    """Set the articulation config ``robot_cfg`` from the robot model its urdf (``spawn.asset_path``) belongs to.

    * Each actuator group's ``armature`` and ``friction``: per joint, from its motor in ``motors.yaml``.
    * ``init_state.pos``'s height: the soles' (the lowest collision point of ``foot_links``) at the default joint pose,
      raised by ``spawn_clearance`` (m).

    Raises ``HardwareModelError`` when the model is missing or malformed, an actuated joint is in no actuator group or in
    several, a group drives no joint, or a group sets a joint limit (the urdf's are used). Each group with a
    ``check_hardware(joints)`` method is also given the urdf's joints, to check the model it assumes.
    Call it again after changing the urdf: it replaces what an earlier call set.
    """
    urdf = robot_cfg.spawn.asset_path
    joints = load_urdf_joints(urdf)
    motors = joint_motors(urdf)
    actuated = [name for name, joint in joints.items() if joint.actuated]

    problems, owner = [], {}
    for group, cfg in robot_cfg.actuators.items():
        set_limits = [field for field in LIMIT_FIELDS if getattr(cfg, field, None) is not None]
        if set_limits:
            problems.append(f"actuator group {group} sets {set_limits}: joint limits come from the urdf")
        names = _group_joints(cfg, actuated)
        if not names:
            problems.append(f"actuator group {group} ({cfg.joint_names_expr}) drives none of the urdf's joints")
        for name in names:
            if name in owner:
                problems.append(f"{name} is in actuator groups {owner[name]} and {group}")
            owner[name] = group
        cfg.armature = {re.escape(name): motors[name].armature for name in names}
        cfg.friction = {re.escape(name): motors[name].friction for name in names}
        check = getattr(cfg, "check_hardware", None)
        if callable(check):
            try:
                check(joints)
            except HardwareModelError as error:
                problems.append(f"actuator group {group}: {error}")
    uncovered = [name for name in actuated if name not in owner]
    if uncovered:
        problems.append(f"no actuator group drives {uncovered}")
    if problems:
        raise HardwareModelError(f"{urdf}: " + "; ".join(problems))

    joint_pos = resolve_joint_values(dict(robot_cfg.init_state.joint_pos), list(joints))
    height = -lowest_point(urdf, joint_pos, foot_links) + spawn_clearance
    x, y, _ = robot_cfg.init_state.pos
    robot_cfg.init_state.pos = (x, y, height)
