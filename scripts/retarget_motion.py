"""Retarget an AMP motion clip from the robot model it was recorded on to another version of that robot model.

A clip stores joint angles in its urdf's joint conventions, and body states from its urdf's kinematics. When the robot
model changes (a joint's zero or axis moves, links change length), the clip has to be converted, or the AMP
discriminator rewards poses the robot never meant:

1. Joint angles: each joint's mapping ``target = sign * source + offset`` is derived from the two urdfs.
   * Same origin rotation and axis in both: identity.
   * Otherwise: solved so that the next joint down the chain (its origin, seen from this joint's parent link) points
     the same way in both models over the source's joint range; refused unless the fit is within ``--max-error-deg``.
   * A joint with no downstream joint common to both models can't be solved that way; it must be listed in
     ``ASSUMED`` with the reason, or the script stops.
2. Body states: every body's pose is recomputed from the root pose and the converted joint angles with the target
   urdf's kinematics (joints the clip doesn't have, such as the neck, at 0); velocities by central differences.
3. Ground contact: the root is raised or lowered, frame by frame, by the change in the lowest foot sole point (the
   feet's collision geometry), so the feet stay on the ground as in the source clip.

Joint velocities are the source's, times each joint's sign. The output has the source's keys and layout, plus
``retarget_*`` keys recording the two urdfs (sha256) and the joint mappings.

Usage:
    python scripts/retarget_motion.py SOURCE.npz SOURCE.urdf TARGET.urdf OUT.npz [--foot-links L R]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET

import numpy as np

# Joints whose mapping can't be derived from the urdfs, with the mapping and why.
ASSUMED = {
    # Nothing is attached below the wrist yaw joint in either 23/25-joint model, and the wrist yaw link's mesh is
    # two-fold symmetric about the forearm, so its zero can't be matched from geometry (mesh alignment fits equally
    # at +90 and -90 degrees). Both models turn it the same way about the forearm; the angle is kept as recorded,
    # around the default pose's wrist angle of 0.
    r".*_wrist_yaw_joint": (1.0, 0.0, "wrist yaw zero not determinable from the urdfs; angle kept as recorded"),
}


# --- urdf kinematics, vectorized over frames


def _floats(text, default="0 0 0"):
    return np.array([float(v) for v in (text or default).split()])


def _rot(axis, angle):
    """Rotation matrices (N, 3, 3) about a unit axis by angles (N,)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    angle = np.atleast_1d(angle)[:, None, None]
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def _rpy(r, p, y):
    return _rot((0, 0, 1), y)[0] @ _rot((0, 1, 0), p)[0] @ _rot((1, 0, 0), r)[0]


class Model:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            self.sha256 = hashlib.sha256(f.read()).hexdigest()
        root = ET.parse(path).getroot()
        self.links = {link.get("name"): link for link in root.findall("link")}
        self.joints = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            a = j.find("axis")
            self.joints[j.get("name")] = {
                "type": j.get("type"),
                "parent": j.find("parent").get("link"),
                "child": j.find("child").get("link"),
                "xyz": _floats(o.get("xyz") if o is not None else None),
                "rot": _rpy(*_floats(o.get("rpy") if o is not None else None)),
                "axis": _floats(a.get("xyz"), "1 0 0") if a is not None else np.array([1.0, 0.0, 0.0]),
                "lower": float(j.find("limit").get("lower")) if j.find("limit") is not None else -math.pi,
                "upper": float(j.find("limit").get("upper")) if j.find("limit") is not None else math.pi,
            }
        children = {j["child"] for j in self.joints.values()}
        self.root = next(name for name in self.links if name not in children)
        self.child_joints = {}
        for name, j in self.joints.items():
            self.child_joints.setdefault(j["parent"], []).append(name)

    def fk(self, root_pos, root_rot, angles: dict):
        """World rotation (N, 3, 3) and position (N, 3) of every link."""
        n = len(root_pos)
        rot, pos = {self.root: root_rot}, {self.root: root_pos}
        stack = [self.root]
        while stack:
            link = stack.pop()
            for name in self.child_joints.get(link, []):
                j = self.joints[name]
                r = rot[link] @ j["rot"]
                p = pos[link] + np.einsum("nij,j->ni", rot[link], j["xyz"])
                if j["type"] in ("revolute", "continuous"):
                    r = r @ _rot(j["axis"], angles.get(name, np.zeros(n)))
                rot[j["child"]], pos[j["child"]] = r, p
                stack.append(j["child"])
        return rot, pos

    def lowest_sole(self, rot, pos, feet):
        """Lowest world z (N,) of the feet's collision geometry."""
        lowest = None
        for foot in feet:
            for c in self.links[foot].findall("collision"):
                o = c.find("origin")
                c_xyz = _floats(o.get("xyz") if o is not None else None)
                c_rot = _rpy(*_floats(o.get("rpy") if o is not None else None))
                shape = c.find("geometry")[0]
                if shape.tag == "sphere":
                    corners, pad = np.zeros((1, 3)), float(shape.get("radius"))
                elif shape.tag == "box":
                    half = _floats(shape.get("size")) / 2
                    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
                    pad = 0.0
                else:
                    raise SystemExit(f"{self.path}: {foot} has {shape.tag} collision geometry; spheres and boxes only")
                local = c_xyz + corners @ c_rot.T  # (k, 3) in the foot frame
                z = pos[foot][:, None, 2] + np.einsum("nj,kj->nk", rot[foot][:, 2, :], local) - pad
                z = z.min(axis=1)
                lowest = z if lowest is None else np.minimum(lowest, z)
        return lowest


# --- joint mappings


def _downstream(model, joint):
    return {name: model.joints[name]["xyz"] for name in model.child_joints.get(model.joints[joint]["child"], [])}


def derive_mapping(src: Model, tgt: Model, joint: str, max_error_deg: float):
    """(sign, offset, how) for ``joint``: target angle = sign * source angle + offset."""
    s, t = src.joints[joint], tgt.joints[joint]
    if np.allclose(s["rot"], t["rot"], atol=1e-4) and np.allclose(s["axis"], t["axis"], atol=1e-4):
        return 1.0, 0.0, "identity (same frame and axis)"
    common = [name for name in _downstream(src, joint) if name in _downstream(tgt, joint)]
    usable = []
    for name in common:
        ds, dt = _downstream(src, joint)[name], _downstream(tgt, joint)[name]
        # A point on the joint's axis doesn't move with the joint.
        if np.linalg.norm(np.cross(ds, s["axis"])) > 1e-3 and np.linalg.norm(np.cross(dt, t["axis"])) > 1e-3:
            usable.append((name, ds, dt))
    if not usable:
        for pattern, (sign, offset, why) in ASSUMED.items():
            if re.fullmatch(pattern, joint):
                return sign, offset, f"assumed: {why}"
        raise SystemExit(f"{joint}: frames differ and no downstream joint to match; add it to ASSUMED with the reason")
    name, ds, dt = usable[0]
    q = np.linspace(s["lower"], s["upper"], 61)

    def direction(j, d, angles):
        v = np.einsum("ij,njk,k->ni", j["rot"], _rot(j["axis"], angles), d)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    vs = direction(s, ds, q)
    best = None
    for sign in (1.0, -1.0):
        grid = np.linspace(-math.pi, math.pi, 7201)
        errors = [np.degrees(np.arccos(np.clip((vs * direction(t, dt, sign * q + c)).sum(1), -1, 1))).max()
                  for c in grid]
        i = int(np.argmin(errors))
        if best is None or errors[i] < best[2]:
            best = (sign, float(grid[i]), float(errors[i]))
    sign, offset, error = best
    if error > max_error_deg:
        raise SystemExit(f"{joint}: no angle mapping matches {name}'s direction within {max_error_deg} deg ({error:.2f})")
    return sign, offset, f"solved from {name}'s direction (max error {error:.2f} deg)"


# --- velocities


def _central_diff(x, dt):
    v = np.empty_like(x)
    v[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    v[0], v[-1] = (x[1] - x[0]) / dt, (x[-1] - x[-2]) / dt
    return v


def _ang_vel(rot, dt):
    """World angular velocity (N, 3) from world rotations (N, 3, 3), by central differences."""
    def log(r):
        cos = np.clip((np.trace(r, axis1=1, axis2=2) - 1) / 2, -1, 1)
        angle = np.arccos(cos)
        w = np.stack([r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], axis=1)
        scale = np.where(angle > 1e-8, angle / (2 * np.sin(np.maximum(angle, 1e-8))), 0.5)
        return w * scale[:, None]

    w = np.empty((len(rot), 3))
    w[1:-1] = log(rot[2:] @ np.swapaxes(rot[:-2], 1, 2)) / (2 * dt)
    w[0] = log(rot[1:2] @ np.swapaxes(rot[0:1], 1, 2))[0] / dt
    w[-1] = log(rot[-1:] @ np.swapaxes(rot[-2:-1], 1, 2))[0] / dt
    return w


def _quat_wxyz(rot):
    """Unit quaternions (N, 4) w x y z, w >= 0, from rotation matrices (N, 3, 3)."""
    m = rot
    w = np.sqrt(np.maximum(0, 1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2])) / 2
    x = np.sqrt(np.maximum(0, 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2])) / 2
    y = np.sqrt(np.maximum(0, 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2])) / 2
    z = np.sqrt(np.maximum(0, 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2])) / 2
    x = np.copysign(x, m[:, 2, 1] - m[:, 1, 2])
    y = np.copysign(y, m[:, 0, 2] - m[:, 2, 0])
    z = np.copysign(z, m[:, 1, 0] - m[:, 0, 1])
    q = np.stack([w, x, y, z], axis=1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _rot_from_xyzw(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], 1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], 1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1),
    ], 1)


# --- main


def retarget(source_npz, source_urdf, target_urdf, out_npz, feet, max_error_deg=1.0):
    data = dict(np.load(source_npz))
    src, tgt = Model(source_urdf), Model(target_urdf)
    names = [str(n) for n in data["joint_names"]]
    bodies = [str(n) for n in data["body_names"]]
    missing = [b for b in bodies if b not in tgt.links] + [j for j in names if j not in tgt.joints]
    if missing:
        raise SystemExit(f"{target_urdf} lacks {missing}")
    dt = 1.0 / float(np.asarray(data["fps"]).reshape(-1)[0])

    mappings = {}
    print(f"{'joint':28s} {'sign':>5s} {'offset':>9s}  how")
    for name in names:
        sign, offset, how = derive_mapping(src, tgt, name, max_error_deg)
        mappings[name] = (sign, offset)
        print(f"{name:28s} {sign:+5.0f} {offset:+9.4f}  {how}")
    q_src, v_src = data["joint_pos"].astype(np.float64), data["joint_vel"].astype(np.float64)
    signs = np.array([mappings[n][0] for n in names])
    offsets = np.array([mappings[n][1] for n in names])
    q_tgt, v_tgt = q_src * signs + offsets, v_src * signs
    lo = np.array([tgt.joints[n]["lower"] for n in names])
    hi = np.array([tgt.joints[n]["upper"] for n in names])
    outside = [(n, float(q_tgt[:, i].min()), float(q_tgt[:, i].max())) for i, n in enumerate(names)
               if (q_tgt[:, i] < lo[i] - 1e-3).any() or (q_tgt[:, i] > hi[i] + 1e-3).any()]
    if outside:
        raise SystemExit(f"retargeted angles outside the target urdf's limits: {outside}")

    root_pos = data["root_pos"].astype(np.float64)
    root_rot = _rot_from_xyzw(data["root_rot"].astype(np.float64))
    src_rot, src_pos = src.fk(root_pos, root_rot, {n: q_src[:, i] for i, n in enumerate(names)})
    # The clip's own body states must be its urdf's kinematics, or this isn't the urdf it was recorded on. Compared on
    # average: a clip's body states can lag its joint angles slightly, which shows as a larger error at the ends of
    # fast-moving limbs but averages out; another urdf's link lengths don't.
    recorded = data["body_pos_w"].astype(np.float64)
    offsets = [np.linalg.norm((src_pos[b] - recorded[:, k]).mean(axis=0)) for k, b in enumerate(bodies)]
    worst = max(np.linalg.norm(src_pos[b] - recorded[:, k], axis=1).max() for k, b in enumerate(bodies))
    print(f"source urdf vs the clip's body positions: mean offset at most {max(offsets) * 1000:.2f} mm"
          f" (largest single frame {worst * 1000:.1f} mm)")
    if max(offsets) > 0.001:
        raise SystemExit(f"{source_urdf} doesn't reproduce the clip's body positions ({max(offsets) * 1000:.1f} mm)")

    angles = {n: q_tgt[:, i] for i, n in enumerate(names)}
    _, tgt_pos0 = tgt.fk(root_pos, root_rot, angles)
    rot0, _ = tgt.fk(root_pos, root_rot, angles)
    lift = src.lowest_sole(src_rot, src_pos, feet) - tgt.lowest_sole(rot0, tgt_pos0, feet)
    root_pos_t = root_pos.copy()
    root_pos_t[:, 2] += lift
    tgt_rot, tgt_pos = tgt.fk(root_pos_t, root_rot, angles)

    out = dict(data)
    out["joint_pos"] = q_tgt.astype(np.float32)
    out["dof_pos"] = q_tgt.astype(np.float32)
    out["joint_vel"] = v_tgt.astype(np.float32)
    out["root_pos"] = root_pos_t.astype(np.float32)
    out["body_pos_w"] = np.stack([tgt_pos[b] for b in bodies], 1).astype(np.float32)
    out["body_quat_w"] = np.stack([_quat_wxyz(tgt_rot[b]) for b in bodies], 1).astype(np.float32)
    # Velocities within each recording: a file can hold several (clip_lengths), and differences across a seam are
    # meaningless.
    seams = np.cumsum(np.asarray(data.get("clip_lengths", [len(q_src)])))[:-1]

    def per_clip(fn, x):
        return np.concatenate([fn(part, dt) for part in np.split(x, seams)])

    out["body_lin_vel_w"] = np.stack([per_clip(_central_diff, tgt_pos[b]) for b in bodies], 1).astype(np.float32)
    out["body_ang_vel_w"] = np.stack([per_clip(_ang_vel, tgt_rot[b]) for b in bodies], 1).astype(np.float32)
    rel = out["body_pos_w"].astype(np.float64) - root_pos_t[:, None]
    out["local_body_pos"] = np.einsum("nji,nkj->nki", root_rot, rel).astype(np.float32)
    out["retarget_source_urdf_sha256"] = np.array(src.sha256)
    out["retarget_target_urdf_sha256"] = np.array(tgt.sha256)
    out["retarget_joint_mappings"] = np.array(json.dumps(mappings))
    np.savez_compressed(out_npz, **out)

    # How the retargeted clip compares with the source.
    print(f"root lifted by {lift.min() * 1000:.1f} .. {lift.max() * 1000:.1f} mm (mean {lift.mean() * 1000:.1f})")
    sole = tgt.lowest_sole(tgt_rot, tgt_pos, feet)
    print(f"lowest sole height after: {sole.min() * 1000:.2f} .. {sole.max() * 1000:.2f} mm")
    # Limb ends relative to where their limb starts, in that link's frame: the converted angles should put them where
    # the source did, up to the change in link lengths.
    for end, start in (("left_wrist_yaw_link", "left_shoulder_pitch_link"), ("right_wrist_yaw_link", "right_shoulder_pitch_link"),
                       ("left_ankle_roll_link", "left_hip_pitch_link"), ("right_ankle_roll_link", "right_hip_pitch_link")):
        if end in tgt_pos and start in tgt_pos and end in src_pos and start in src_pos:
            rel_t = np.einsum("nji,nj->ni", tgt_rot[start], tgt_pos[end] - tgt_pos[start])
            rel_s = np.einsum("nji,nj->ni", src_rot[start], src_pos[end] - src_pos[start])
            d = np.linalg.norm(rel_t - rel_s, axis=1)
            reach = np.linalg.norm(rel_t, axis=1).mean() / np.linalg.norm(rel_s, axis=1).mean()
            print(f"{end:22s} from {start:26s} vs source: mean {d.mean() * 1000:5.1f} mm, max {d.max() * 1000:5.1f}"
                  f" (reach x{reach:.3f})")
    # How fast a planted foot slides (its lowest point within 1 cm of the lowest sole), before and after.
    for label, model, r, p in (("source", src, src_rot, src_pos), ("retargeted", tgt, tgt_rot, tgt_pos)):
        ground = model.lowest_sole(r, p, feet)
        speeds = []
        for foot in feet:
            planted = model.lowest_sole(r, p, [foot]) < ground + 0.01
            speed = np.linalg.norm(per_clip(_central_diff, p[foot])[:, :2], axis=1)
            speeds.append(speed[planted])
        speeds = np.concatenate(speeds)
        print(f"planted-foot slide, {label:10s}: median {np.median(speeds) * 100:.1f} cm/s,"
              f" 90th percentile {np.percentile(speeds, 90) * 100:.1f} cm/s")
    print(f"wrote {out_npz}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source_npz")
    p.add_argument("source_urdf")
    p.add_argument("target_urdf")
    p.add_argument("out_npz")
    p.add_argument("--foot-links", nargs="+", default=["left_ankle_roll_link", "right_ankle_roll_link"])
    p.add_argument("--max-error-deg", type=float, default=1.0)
    args = p.parse_args()
    retarget(args.source_npz, args.source_urdf, args.target_urdf, args.out_npz, args.foot_links, args.max_error_deg)


if __name__ == "__main__":
    main()
