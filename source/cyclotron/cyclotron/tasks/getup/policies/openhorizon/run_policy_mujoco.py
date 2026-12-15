"""Run an Asimov 1 get-up or safe-fall policy (ONNX) in MuJoCo, standalone.

Needs only numpy, mujoco (3.x) and onnxruntime, plus the Asimov 1 MJCF
(asimov-1/sim-model/xmls/asimov_1.xml). Everything about the policy interface
(observation layout, scales, history, action mapping, default pose, PD gains,
motor torque-speed curve, fall trigger) is read from policy_spec.json.

    pip install numpy mujoco onnxruntime
    python run_policy_mujoco.py --mjcf asimov-1/sim-model/xmls/asimov_1.xml \
        --onnx getup.onnx --spec getup_policy_spec.json --mode getup --episodes 20
    # watch it (needs a display; on macOS run with `mjpython` instead of `python`):
    python run_policy_mujoco.py ... --mode safefall --view
    # push -> safe-fall -> settle -> get-up, recorded to a video:
    python run_policy_mujoco.py --mjcf ... --mode chain \
        --onnx safefall.onnx --spec safefall_policy_spec.json \
        --getup-onnx getup.onnx --getup-spec getup_policy_spec.json --video chain.mp4

Get-up starts from fallen poses made by dropping the robot limp from random
orientations; safe-fall starts standing with an unrecoverable push (0.8-2.0 m/s).
Chain mode runs safe-fall from the push, waits until the robot has settled, then
hands over to get-up. ``--video`` needs imageio with ffmpeg (pip install imageio[ffmpeg]).
The robot's collision shapes are enlarged exactly as in training (the upstream
MJCF collision shapes were tuned for walking, not for lying on the floor).

Simulation only. This is not a hardware controller.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time

import mujoco
import numpy as np

# Collision overlay used in training: (name, body, type, size, pos, fromto).
_REMOVE = ("floor", "waist_yaw_link_collision", "pelvis_collision", "neck_pitch_link_collision")
_ADD = (
    ("torso_collision", "waist_yaw_link", "box", (0.105, 0.10, 0.175), (-0.008, 0, 0.195), None),
    ("pelvis_box_collision", "pelvis_link", "box", (0.066, 0.067, 0.09), (-0.058, 0, -0.012), None),
    ("head_collision", "neck_pitch_link", "box", (0.084, 0.066, 0.092), (0.012, 0, 0.041), None),
    (
        "left_upper_arm_collision",
        "left_shoulder_yaw_link",
        "capsule",
        (0.033,),
        None,
        (0, 0, -0.02, 0, 0, -0.11),
    ),
    (
        "right_upper_arm_collision",
        "right_shoulder_yaw_link",
        "capsule",
        (0.033,),
        None,
        (0, 0, -0.02, 0, 0, -0.11),
    ),
    ("left_hand_collision", "left_wrist_yaw_link", "sphere", (0.025,), (0.004, 0, -0.003), None),
    ("right_hand_collision", "right_wrist_yaw_link", "sphere", (0.025,), (0.004, 0, -0.003), None),
    (
        "left_shoulder_collision",
        "left_shoulder_pitch_link",
        "capsule",
        (0.035,),
        None,
        (0, 0.03, 0, 0, 0.07, 0),
    ),
    (
        "right_shoulder_collision",
        "right_shoulder_pitch_link",
        "capsule",
        (0.035,),
        None,
        (0, -0.03, 0, 0, -0.07, 0),
    ),
)
_TYPES = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
}


def build_model(mjcf: str, timestep: float) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(mjcf)
    for g in list(spec.geoms):
        if g.name in _REMOVE:
            spec.delete(g)
    for name, body, gtype, size, pos, fromto in _ADD:
        g = spec.body(body).add_geom(name=name, type=_TYPES[gtype])
        g.size[: len(size)] = size
        if pos is not None:
            g.pos = pos
        if fromto is not None:
            g.fromto = fromto
        g.group, g.contype, g.conaffinity, g.condim = 3, 1, 1, 3
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations, spec.option.ls_iterations = 10, 20
    ground = spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0, 0, 0.05),
        friction=(1.0, 0.005, 0.0001),
        condim=3,
    )
    if any(m.name == "groundplane" for m in spec.materials):
        ground.material = "groundplane"  # looks only
    return spec.compile()


class Recorder:
    """Offscreen frames from a camera that follows the pelvis, one per policy step."""

    def __init__(self, model, path, width=960, height=544):
        import imageio

        self.renderer = mujoco.Renderer(model, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = model.body("pelvis_link").id
        self.cam.distance, self.cam.elevation, self.cam.azimuth = 2.6, -15.0, 135.0
        self.writer = imageio.get_writer(path, fps=50, quality=8, macro_block_size=8)

    def frame(self, d):
        self.renderer.update_scene(d, self.cam)
        self.writer.append_data(self.renderer.render())

    def close(self):
        self.writer.close()


class Policy:
    def __init__(self, onnx: str, spec: dict, model: mujoco.MjModel):
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx, o, providers=["CPUExecutionProvider"])
        self.spec = spec
        a = spec["action"]
        self.names, self.scale = a["joint_order"], a["scale"]
        self.default = np.array([spec["default_joint_pos"][n] for n in self.names])
        self.qadr = np.array([model.joint(n).qposadr[0] for n in self.names])
        self.vadr = np.array([model.joint(n).dofadr[0] for n in self.names])
        self.obs_idx = np.array(
            [self.names.index(n) for n in spec["observation"]["obs_joint_order"]]
        )
        groups = [
            next(
                g for g in spec["pd_gains"].values() if any(re.fullmatch(p, n) for p in g["joints"])
            )
            for n in self.names
        ]
        for key in ("kp", "kd", "effort_limit", "peak_torque", "velocity_limit"):
            setattr(self, key, np.array([g[key] for g in groups]))
        for i, g in zip(self.vadr, groups, strict=True):
            model.dof_armature[i], model.dof_frictionloss[i], model.dof_damping[i] = (
                g["armature"],
                g["friction"],
                0.0,
            )
        self.terms = [(t["name"], float(t["scale"])) for t in spec["observation"]["terms"]]
        self.hist = spec["observation"]["history_length"]
        self.gyro = model.sensor_adr[model.sensor("imu_ang_vel").id]
        self.pelvis = model.body("pelvis_link").id
        self.reset()

    def reset(self):
        self.last, self.buf, self.target = np.zeros(len(self.names)), {}, self.default.copy()
        self.command = np.zeros(3)  # (vx, vy, wz), walking policy only

    def gravity(self, d):
        return d.xmat[self.pelvis].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])

    def _term(self, name, d):
        return {
            "base_ang_vel": lambda: d.sensordata[self.gyro : self.gyro + 3].copy(),
            "projected_gravity": lambda: self.gravity(d),
            "joint_pos": lambda: (d.qpos[self.qadr] - self.default)[self.obs_idx],
            "joint_vel": lambda: d.qvel[self.vadr][self.obs_idx],
            "actions": lambda: self.last.copy(),
            "velocity_command": lambda: self.command.copy(),
        }[name]()

    def step(self, d, active=True):
        parts = []
        for name, scale in self.terms:
            v = self._term(name, d) * scale
            b = self.buf.setdefault(name, [v] * self.hist)
            b.pop(0)
            b.append(v)
            parts.append(np.concatenate(b))
        obs = np.concatenate(parts).astype(np.float32)[None]
        a = self.sess.run(None, {"obs": obs})[0][0].astype(np.float64)
        self.last = a if active else np.zeros_like(a)
        self.target = self.default + self.scale * self.last

    def torque(self, d):
        q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
        tau = self.kp * (self.target - q) - self.kd * qd
        vmax = self.velocity_limit * (1 + self.effort_limit / self.peak_torque)
        v = np.clip(qd, -vmax, vmax)
        hi = np.minimum(self.effort_limit, self.peak_torque * (1 - v / self.velocity_limit))
        lo = np.maximum(-self.effort_limit, -self.peak_torque * (1 + v / self.velocity_limit))
        return np.clip(tau, lo, hi)


def random_fallen_state(model, d, pol, rng):
    """Drop the robot limp from a random orientation and let it settle (2.5 s)."""
    mujoco.mj_resetData(model, d)
    d.qpos[:3] = [0, 0, rng.uniform(0.4, 0.7)]
    q = rng.normal(size=4)
    d.qpos[3:7] = q / np.linalg.norm(q)
    lo, hi = model.jnt_range[[model.joint(n).id for n in pol.names]].T
    d.qpos[pol.qadr] = rng.uniform(lo * 0.7 + hi * 0.3, lo * 0.3 + hi * 0.7)
    for _ in range(500):
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[pol.vadr] = -0.5 * d.qvel[pol.vadr]
        mujoco.mj_step(model, d)
    d.qvel[:] = 0.0


def _physics(model, d, pol, decim, viewer, rec):
    for _ in range(decim):
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[pol.vadr] = pol.torque(d)
        mujoco.mj_step(model, d)
    if viewer is not None:
        viewer.sync()
        time.sleep(max(0.0, model.opt.timestep * decim - 0.002))
    if rec is not None:
        rec.frame(d)


def _standing_push(d, pol, rng):
    d.qpos[:3] = [0, 0, 0.62]
    d.qpos[3] = 1.0
    d.qpos[pol.qadr] = pol.default
    h, s = rng.uniform(0, 2 * math.pi), rng.uniform(0.8, 2.0)
    d.qvel[:6] = [
        s * math.cos(h),
        s * math.sin(h),
        0,
        *rng.uniform(-1, 1, 2),
        rng.uniform(-0.5, 0.5),
    ]


def walking_spec(spec: dict) -> dict:
    """Interface of Menlo's stock walking policy (Hugging Face Menlo/asimov1-locomotion-0818,
    env.yaml): no history; gyro x0.25, gravity, command (vx, vy, wz), joint position and
    velocity x0.1 in the same slot order as ours, last action. Same action mapping and
    PD gains; we keep our (rated-torque) motor model for it too."""
    out = json.loads(json.dumps(spec))
    out["observation"] = {
        **spec["observation"],
        "history_length": 1,
        "terms": [
            {"name": "base_ang_vel", "scale": 0.25},
            {"name": "projected_gravity", "scale": 1.0},
            {"name": "velocity_command", "scale": 1.0},
            {"name": "joint_pos", "scale": 1.0},
            {"name": "joint_vel", "scale": 0.1},
            {"name": "actions", "scale": 1.0},
        ],
    }
    return out


def walk_chain_episode(model, d, walk, sf, gu, spec, rng, viewer=None, rec=None, speed=0.5):
    """Walk 2 s -> push -> safe-fall -> get-up -> walk 4 s. Success: walking again
    at the end without having fallen a second time."""
    mujoco.mj_resetData(model, d)
    dt = model.opt.timestep
    decim = round(1.0 / spec["rate_hz"] / dt)
    step_s = dt * decim
    for p in (walk, sf, gu):
        p.reset()
    d.qpos[:3] = [0, 0, 0.62]
    d.qpos[3] = 1.0
    d.qpos[walk.qadr] = walk.default
    mujoco.mj_forward(model, d)
    walk.command[:] = (speed, 0.0, 0.0)
    trig = spec["fall_trigger"]["deploy_defaults"]
    cos_tilt, w_max = math.cos(math.radians(trig["tilt_deg"])), trig["ang_vel"]
    cos_fallen = math.cos(math.radians(70.0))  # walking policy's training termination
    torso = model.body("waist_yaw_link").id
    phase, t_phase, quiet, stood = "walk", 0.0, 0.0, 0.0
    out = {"false_trigger": False, "fell_after_push": False, "success": False}
    for k in range(int(25.0 / step_s)):
        t = (k + 1) * step_s
        if phase in ("walk", "walk_again"):
            if phase == "walk" and abs(t - 2.0) < step_s / 2:
                h, s = rng.uniform(0, 2 * math.pi), rng.uniform(1.2, 2.0)
                d.qvel[0] += s * math.cos(h)
                d.qvel[1] += s * math.sin(h)
                out["push_heading"], out["push_speed"] = round(h, 2), round(s, 2)
            w = d.sensordata[walk.gyro : walk.gyro + 3]
            tilted = (-walk.gravity(d)[2] < cos_tilt) or (w @ w > w_max**2)
            if phase == "walk" and tilted:
                out["false_trigger"] = t < 2.0
                out["fell_after_push"] = t >= 2.0
                phase, t_phase = "safefall", t
                sf.reset()
                sf.step(d, active=True)
                _physics(model, d, sf, decim, viewer, rec)
                continue
            if phase == "walk_again" and -walk.gravity(d)[2] < cos_fallen:
                out["fell_again_after_s"] = round(t - t_phase, 2)
                return out
            walk.step(d)
            _physics(model, d, walk, decim, viewer, rec)
            if phase == "walk_again" and t - t_phase >= 4.0:
                out["success"] = True
                return out
            if phase == "walk" and t >= 6.0:  # pushed but never fell: walking caught it
                out["success"] = True
                return out
        elif phase == "safefall":
            sf.step(d, active=True)
            _physics(model, d, sf, decim, viewer, rec)
            still = np.linalg.norm(d.qvel[:3]) < 0.15 and np.linalg.norm(d.qvel[3:6]) < 0.5
            quiet = quiet + step_s if still else 0.0
            if quiet >= 0.3 or t - t_phase >= 3.0:
                phase, t_phase = "getup", t
                gu.reset()
        elif phase == "getup":
            gu.step(d)
            _physics(model, d, gu, decim, viewer, rec)
            up = d.xmat[torso].reshape(3, 3)[2, 2] > 0.9 and d.xpos[gu.pelvis][2] > 0.55
            stood = stood + step_s if up else 0.0
            if stood >= 2.0:
                out["back_up_s"] = round(t, 2)
                phase, t_phase = "walk_again", t
                walk.reset()
                walk.command[:] = (speed, 0.0, 0.0)
    out["stuck_in"] = phase
    return out


def chain_episode(model, d, sf, gu, spec, rng, viewer=None, rec=None):
    """Push -> safe-fall (after the trigger) -> settle -> get-up -> stand 2 s."""
    mujoco.mj_resetData(model, d)
    dt = model.opt.timestep
    decim = round(1.0 / spec["rate_hz"] / dt)
    sf.reset()
    gu.reset()
    _standing_push(d, sf, rng)
    trig = spec["fall_trigger"]["deploy_defaults"]
    cos_tilt, w_max = math.cos(math.radians(trig["tilt_deg"])), trig["ang_vel"]
    mujoco.mj_forward(model, d)
    torso = model.body("waist_yaw_link").id
    fired, quiet, t_fired, handover = False, 0.0, None, None
    stood = 0.0
    for k in range(int(16.0 / (dt * decim))):
        t = (k + 1) * dt * decim
        if handover is None:
            w = d.sensordata[sf.gyro : sf.gyro + 3]
            fired = fired or (-sf.gravity(d)[2] < cos_tilt) or (w @ w > w_max**2)
            t_fired = t if fired and t_fired is None else t_fired
            sf.step(d, active=fired)
            _physics(model, d, sf, decim, viewer, rec)
            # Settled: base nearly still for 0.3 s, or 3 s after the trigger.
            still = np.linalg.norm(d.qvel[:3]) < 0.15 and np.linalg.norm(d.qvel[3:6]) < 0.5
            quiet = quiet + dt * decim if (fired and still) else 0.0
            if fired and (quiet >= 0.3 or t - t_fired >= 3.0):
                handover = t
        else:
            gu.step(d)
            _physics(model, d, gu, decim, viewer, rec)
            up = d.xmat[torso].reshape(3, 3)[2, 2] > 0.9 and d.xpos[gu.pelvis][2] > 0.55
            stood = stood + dt * decim if up else 0.0
            if stood >= 2.0:
                return {"success": True, "handover_s": handover, "stand_s": t - 2.0}
    return {"success": False, "handover_s": handover, "stand_s": None}


def episode(model, d, pol, spec, mode, rng, viewer=None, rec=None):
    mujoco.mj_resetData(model, d)
    dt = model.opt.timestep
    decim = round(1.0 / spec["rate_hz"] / dt)
    pol.reset()
    if mode == "getup":
        random_fallen_state(model, d, pol, rng)
        steps = 500
    else:
        _standing_push(d, pol, rng)
        trig = spec["fall_trigger"]["deploy_defaults"]
        cos_tilt, w_max = math.cos(math.radians(trig["tilt_deg"])), trig["ang_vel"]
        fired, steps = False, 150
    mujoco.mj_forward(model, d)
    stood, torso = 0.0, model.body("waist_yaw_link").id
    for k in range(steps):
        if mode == "safefall":
            w = d.sensordata[pol.gyro : pol.gyro + 3]
            fired = fired or (-pol.gravity(d)[2] < cos_tilt) or (w @ w > w_max**2)
            pol.step(d, active=fired)
        else:
            pol.step(d)
        _physics(model, d, pol, decim, viewer, rec)
        if mode == "getup":
            up = (d.xmat[torso].reshape(3, 3)[2, 2]) > 0.9 and d.xpos[pol.pelvis][2] > 0.55
            stood = stood + dt * decim if up else 0.0
            if stood >= 2.0:
                return {"success": True, "time_to_stand_s": (k + 1) * dt * decim - 2.0}
    if mode == "getup":
        return {"success": False, "time_to_stand_s": None}
    g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
    return {"ends_prone_or_supine": bool(abs(g[0]) > 0.7)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mjcf", required=True)
    ap.add_argument("--onnx", required=True, help="the policy (safe-fall policy for --mode chain)")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--mode", choices=["getup", "safefall", "chain", "walk"], required=True)
    ap.add_argument("--getup-onnx", help="--mode chain: the get-up policy")
    ap.add_argument("--getup-spec", help="--mode chain: the get-up policy spec")
    ap.add_argument(
        "--walk-onnx",
        help="--mode walk: Menlo's walking policy.onnx (huggingface.co/Menlo/asimov1-locomotion-0818)",
    )
    ap.add_argument("--walk-speed", type=float, default=0.5, help="--mode walk: forward m/s")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--view", action="store_true", help="open the MuJoCo viewer")
    ap.add_argument("--video", help="write an MP4 of all episodes (offscreen)")
    args = ap.parse_args()
    if args.mode in ("chain", "walk") and not (args.getup_onnx and args.getup_spec):
        ap.error(f"--mode {args.mode} needs --getup-onnx and --getup-spec")
    if args.mode == "walk" and not args.walk_onnx:
        ap.error("--mode walk needs --walk-onnx")

    spec = json.load(open(args.spec))
    model = build_model(args.mjcf, spec["physics_dt"])
    pol = Policy(args.onnx, spec, model)
    gu = walk = None
    if args.mode in ("chain", "walk"):
        gu = Policy(args.getup_onnx, json.load(open(args.getup_spec)), model)
    if args.mode == "walk":
        walk = Policy(args.walk_onnx, walking_spec(spec), model)
    rng = np.random.default_rng(args.seed)
    data = mujoco.MjData(model)
    viewer = rec = None
    if args.view:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(model, data)
    if args.video:
        rec = Recorder(model, args.video)
    try:
        if args.mode == "walk":
            results = [
                walk_chain_episode(
                    model, data, walk, pol, gu, spec, rng, viewer, rec, args.walk_speed
                )
                for _ in range(args.episodes)
            ]
        elif args.mode == "chain":
            results = [
                chain_episode(model, data, pol, gu, spec, rng, viewer, rec)
                for _ in range(args.episodes)
            ]
        else:
            results = [
                episode(model, data, pol, spec, args.mode, rng, viewer, rec)
                for _ in range(args.episodes)
            ]
    finally:
        if rec is not None:
            rec.close()
    if args.mode == "getup":
        ok = [r for r in results if r["success"]]
        print(
            f"get-up success {len(ok)}/{len(results)}; median time "
            f"{np.median([r['time_to_stand_s'] for r in ok]) if ok else float('nan'):.2f} s"
        )
    elif args.mode == "walk":
        n = len(results)
        fell = sum(r["fell_after_push"] for r in results)
        print(
            f"walking again at the end: {sum(r['success'] for r in results)}/{n}; "
            f"push caused a fall in {fell}/{n} (the rest were caught by the walking policy); "
            f"false fall triggers while walking: {sum(r['false_trigger'] for r in results)}/{n}"
        )
        for i, r in enumerate(results):
            if not r["success"]:
                print(f"  episode {i}: failed, {r}")
    elif args.mode == "chain":
        ok = [r for r in results if r["success"]]
        print(
            f"push -> safe-fall -> get-up: standing again in {len(ok)}/{len(results)}; "
            f"median {np.median([r['stand_s'] for r in ok]) if ok else float('nan'):.2f} s "
            "after the push"
        )
    else:
        print(
            f"ended on front or back: {sum(r['ends_prone_or_supine'] for r in results)}/{len(results)}"
        )


if __name__ == "__main__":
    main()
