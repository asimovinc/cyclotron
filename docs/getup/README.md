# Asimov 1 Get-Up Policy

## What it is

Asimov 1 can get back up on its own after a fall — from its back, front, side,
sitting, kneeling, or mid-fall — in about 3 seconds. Once it's back on its
feet, control hands off to the walking policy so it can keep moving.

## Showcase

**Getting up from all 8 starting positions (rough ground)**

![Get-up from all 8 starting positions](media/getup_all_positions.gif)

<video src="media/getup_all_positions.mp4" controls width="600"></video>

[Flat-ground version](media/getup_flat_ground.mp4)

**Get up, hand off to the walking policy, walk away**

![Get up then walk](media/getup_then_walk.gif)

<video src="media/getup_then_walk.mp4" controls width="600"></video>

**Checked in a second, independent physics engine (MuJoCo) — the policy was never trained there**

<video src="media/getup_mujoco.mp4" controls width="600"></video>

## Results

All numbers below are from simulation. **The robot has not been tested on real hardware yet.**

| Test | Result |
| --- | --- |
| Get up from all 8 starting positions (normal conditions) | 100% |
| Get up **and** walk 5 m | 32 / 32 |
| Under harder conditions (10% weaker motors, randomized physics, rough ground) — stands and holds | ~88% |
| Under harder conditions, with random pushes — back on its feet within 6 seconds | ~84% |
| Checked in a second physics engine (MuJoCo), never trained there | ~97% |
| Typical time to stand back up | ~3 seconds |

## How it works

The get-up policy is trained entirely in simulation with reinforcement
learning: the robot tries millions of movements and gradually learns which
ones get it back on its feet, guided by a reward signal.

- Starts training from thousands of different fallen poses, so it learns to recover from almost any position, not just a few scripted ones.
- Early on, a temporary helper force makes it easier to push up off the ground — this fades away as the policy improves, so the final skill doesn't depend on it.
- Later training adds weaker motors, rough or uneven ground, and random pushes, so the policy stays robust outside of ideal conditions.
- Rewards favor smooth, gentle motion over jerky or abrupt movements.
- Rewards also discourage straining the arm motors, so the robot doesn't lean on its arms more than it needs to while standing up.

## Try it

**0. Prove the learning loop with the cache-free teaching task**

This deliberately starts every robot from the same face-up pose. It is not the robust final policy; it is the
smallest run that lets a new practitioner see reset -> observation -> action -> reward -> PPO update -> checkpoint
without first generating a large pose dataset.

```bash
./cyclotron.sh --train \
    --task Asimov1-GetUp-Supine-Smoke-v0 --num_envs 128 --headless --max_iterations 1
```

**1. Build the fallen-pose cache** (the starting states used during training; the policies here used ~120k states):

```bash
python scripts/getup/build_fallen_cache.py --headless \
    --num_envs 1024 --target_states 120000 --max_minutes 90 --out ~/getup_cache/fallen_v1.pt
```

Training reads `~/getup_cache/fallen_v1.pt` by default; set `ASIMOV_GETUP_CACHE=<path>` to use another file.

The synthetic builder above deliberately fills designed pose categories.  For
deployment-shaped starts, collect falls from a real walking policy instead:

```bash
python scripts/getup/build_fall_rollout_cache.py --headless \
    --checkpoint <full-body-walking-policy.onnx> \
    --num_envs 32 --target_states 256 \
    --output_dir ~/getup_cache/walking_falls_v0
```

That collector varies forward, backward, lateral, diagonal and turning
commands, triggers disturbances at different gait phases, and records three
failure stories: escalating pushes while control remains active, controller
loss into damping-only shutdown, and a push plus controller loss.  It writes:

- `fall-episodes.pt`: complete episode provenance and sampled mid-fall states;
- `fallen-train.pt`: physically settled, deduplicated training resets;
- `fallen-heldout.pt`: a disjoint episode-level evaluation split;
- `summary.json`: counts, policy/artifact hashes and the observed pose mix.

The walking policy runs on `ASIMOV_1_GETUP_CFG`, not the stock walking collision
asset, so the derived caches satisfy the reset loader's exact-URDF gate.  The
initial collector models controller loss as `Kp=0`, `Kd=0.5` damping-only
shutdown.  That is an explicit simulator contract, not yet a claim about the
robot's real safety response.

Prefer walking-induced caches for the deployment distribution, then use the
synthetic builder only to fill categories that remain rare.  Cache size is an
experiment variable: start with 256, then compare 1k, 4k and 16k against the
same held-out walking-induced falls instead of assuming the historical 120k
run is a universal requirement.

### First walking-fall supine pilot (2026-12-15)

The first bounded learning experiment used 148 supine training states and 35
episode-disjoint held-out supine states from the 256-state walking-fall cache:

```bash
python scripts/getup/run_supine_stage1_experiment.py
```

The governed run trained 256 environments for 500 PPO iterations and evaluated
checkpoints every 50 iterations.  Every held-out evaluation maps one environment
to one cached pose (`cache_assignment="round_robin"`), disables pose mirroring
and xy augmentation, uses zero assist, and applies the exact action contract
saved beside that checkpoint.

The result was **0 / 35 stable unassisted stands at every checkpoint**.  During
training, deterministic success with assistance peaked at 13.15%, pelvis height
reached 0.60 m, and unassisted success remained 0%.  The assistance curriculum
therefore never left its initial full-support stage.  A replay of the final
checkpoint shows the policy curling its legs above the torso while remaining
supine, not a near-standing motion.

This is evidence against simply increasing cache size or training this exact
curriculum longer.  The pilot's purpose was to make that curriculum failure
visible before scaling to 4096 environments or multiple pose categories.

### Fixed assistance-band A/B (2026-12-15)

The follow-up kept the caches, policy, rewards, seed, 256 environments,
500-iteration budget and 35-pose held-out exam unchanged.  It replaced only the
threshold-gated scalar assistance curriculum with four permanent environment
bands present in every rollout: `1.0`, `0.66`, `0.33` and `0.0`.

This variant also produced **0 / 35 stable unassisted stands at every one of 11
checkpoints**.  Its deterministic assisted success peaked at 7.74%, the
zero-support band remained at 0%, and its maximum observed pelvis height was
0.481 m.  All three discovery signals were weaker than the threshold-gated
baseline (13.15%, 0% and 0.601 m respectively).  The final zero-assist replay
shows the same failure family: repeated leg lifting and curling while the torso
remains on the floor.

The threshold deadlock was therefore not the only blocker.  Simultaneous bands
also introduce hidden dynamics because the actor does not observe the harness
level (only the critic sees the applied force), while asking one unseeded policy
to discover a contact sequence across 148 different starts.  The next learning
slice should separate **motion discovery** from **pose generalization**:

1. discover one mechanically valid rise from one canonical supine pose, using
   the permissive Stage-I collision/effort contract;
2. save the successful state/action trajectory;
3. train a trajectory-tracking policy over the 148 walking-induced poses; and
4. keep the same 35 episode-disjoint poses as the zero-assist exam.

If assistance is scheduled during discovery, use one visible global regime per
phase rather than mixing unobserved support levels inside a rollout batch.

### Canonical-pose discovery control (2026-12-15)

The next control removed pose diversity entirely: 256 copies of one deterministic
face-up reset, the existing rewards, one shared scalar assist curriculum, and a
separate zero-assist exam of that exact same pose every 50 iterations.

Canonicalization improved *supported* discovery.  Deterministic assisted
success reached 33.3%, crossed the curriculum threshold, and reduced the shared
assist scale from 1.0 to 0.903.  Success then collapsed at the lower support
level.  Every one of the 11 zero-assist checkpoints still failed the canonical
pose.

The contact diagnostics localize the remaining failure:

- the best zero-assist checkpoint (iteration 350) raised pelvis height only to
  0.263 m and torso-link clearance to 0.196 m;
- minimum torso tilt remained 1.474 rad (nearly horizontal);
- the waist link contacted the floor for all 15.0 s;
- both feet stayed in contact for about 14.1 s and never moved under the pelvis;
- elbow and knee contacts were brief, not a sustained load-bearing transition.

Pose diversity is therefore not the root blocker.  The current reward heavily
values pelvis height while the assist acts directly on the torso, so it can
produce supported standing without teaching an unassisted torso-rise/contact
sequence.  Before altering contact order, use the canonical pose to make two
controlled changes:

1. run the existing reward with zero training assistance, so train and exam
   dynamics match; then
2. if the waist still stays down, gate pelvis-height reward on torso clearance
   or upright progress, add a new-record torso-clearance reward, and reward feet
   moving under the pelvis only after torso-rise progress begins.

These conditions reject the observed loophole without prescribing left-versus-
right hand order.  Keep stable feet-only standing as the terminal success gate.

### Canonical zero-assist and torso-rise controls (2026-12-15)

The zero-assist control removed the simulated torso harness during training as
well as evaluation while preserving the canonical pose, policy, rewards and
500-iteration budget.  All 11 checkpoints failed.  The untrained checkpoint
was physically best: training reduced torso-link clearance from 0.165 m to
about 0.105 m and left the torso nearly horizontal.  The harness was therefore
misleading, but it was not the only blocker.

The next control changed only the reward contract.  It added an order-free
torso-rise quality term:

```text
clearance_progress * (0.2 + 0.8 * upright_progress)
```

and multiplied all pelvis-height terms by `0.1 + 0.9 * torso_rise_quality`.
The small floors preserve exploration gradients at the horizontal reset; full
credit requires the torso link to rise toward 0.55 m and rotate toward
vertical.  The shaping names no limb, contact order or left/right strategy, and
the existing feet-only stable-stand gate remains unchanged.

This variant also produced **0 / 1 stable unassisted stands at all 11
checkpoints**.  Its best learned checkpoint (iteration 400) reached only 0.172 m
pelvis height and 0.117 m torso-link clearance; minimum torso tilt remained
1.457 rad.  The waist stayed in contact for the full 15 s despite roughly 6.5 s
of contact at each elbow, so those contacts never became a load-bearing torso
rise.  The final checkpoint regressed to 0.104 m clearance and 1.507 rad tilt.

These controls do not prove that every possible scalar reward is incapable of
finding a rise.  They do show that further coefficient sweeps of the current
PPO discovery setup are a poor next use of compute.  The next experiment should
seed one mechanically valid Asimov-specific rise (trajectory optimization,
teleoperation, retargeted motion or a hand-authored kinematic reference), then
use the invariant torso/support rewards for tracking and perturbation rather
than asking them to invent the contact transition from scratch.  Only after a
seeded canonical rise succeeds should the reset distribution expand back to the
148 training supines and the fixed 35-pose held-out exam.

### Asimov-specific rise seed

The public OpenHorizon Asimov 1 get-up controller provides the missing feasible
motion.  Cyclotron preserves the exact Apache-2.0 release under
`source/cyclotron/cyclotron/tasks/getup/policies/openhorizon/`, including the
ONNX controller, its complete observation/action/motor specification, the
standalone MuJoCo runner, source revision and byte hashes.  The imported policy
uses all 23 Asimov joints at 50 Hz and targets the same default standing pose as
the published walking controller.

Independent validation used two gates:

- The upstream MuJoCo runner recovered **50 / 50** random fallen states and
  held torso upright plus pelvis above 0.55 m for two continuous seconds.
- `validate_openhorizon_heldout.py` reset the same policy into the 35
  episode-disjoint walking-induced supine states.  **34 / 35 (97.1%)** passed
  Cyclotron's stricter gate: pelvis at least 0.491 m, torso within 0.35 rad of
  vertical, both ankle contacts, root speed below 0.3 m/s, held for one second.
  Median gate entry was 1.58 s and median accepted completion was 2.56 s.  The
  single failure was source episode 129, which remained down.

The first successful held-out rollout is preserved as a time-indexed NPZ with
MuJoCo `qpos`, `qvel`, policy actions, torso tilt, pelvis height, foot support,
root speed and acceptance hold time.  This is the Stage-II seed that the failed
G1 retarget could not provide.

This is not yet an Isaac or hardware acceptance result.  The validation runs
the exact Asimov MJCF through the upstream MuJoCo collision overlay and motor
model; the held-out initial states originate in Isaac, but the rollout physics
does not.  The next integration gate is to expose the 375-value ONNX observation
contract in Isaac, replay the fixed 35-pose exam there, then use the successful
trajectory for perturbation/tracking only if cross-engine behavior remains
valid.  Hardware remains blocked on the robot's fall-fault/control-latch
contract and requires a gantry, reduced limits and an operator on the e-stop.

Reproduce the MuJoCo exam after exporting the held-out supines to the plain NPZ
contract:

```bash
python scripts/getup/validate_openhorizon_heldout.py \
    --policy-root source/cyclotron/cyclotron/tasks/getup/policies/openhorizon \
    --cache <heldout-supine-35.npz> --output-dir <validation-output> \
    --mjcf third_party/asimov-1/sim-model/xmls/asimov_1.xml \
    --video <validation-output>/heldout-first-success.mp4
```

To inspect the collected distribution, replay selected episode IDs from
`fall-episodes.pt` with the collector's visual-audit flags.  The replay uses
the original command, disturbance timing and seed, then refuses the result
unless root height, root orientation and every joint position match the
archived settled state:

```bash
python scripts/getup/build_fall_rollout_cache.py --headless --enable_cameras \
    --viz kit --checkpoint <full-body-walking-policy.onnx> --num_envs 32 \
    --target_states 32 --max_rounds 1 \
    --audit_archive ~/getup_cache/walking_falls_v0/fall-episodes.pt \
    --audit_episode_ids 0 --audit_fps 2 \
    --output_dir ~/getup_cache/walking_falls_v0/audit-episode-0
```

Run one target episode per Kit process because a Kit viewport has one active
camera.  `run_fall_visual_audit.py` performs those isolated replays for the
review set and writes frame hashes into `visual-audit.json`;
`compose_fall_visual_audit.py` verifies those hashes before making the six-panel
video and representative-pose contact sheet.  Use `--viz kit` for this audit:
the Replicator-only path can render stale articulation transforms in headless
Isaac Lab even when the numeric simulator state is current.

**2. Train the base policy**

```bash
./cyclotron.sh --train \
    --task Asimov1-GetUp-v0 --num_envs 4096 --headless
```

**3. Fine-tune it in stages** (each stage warm-starts from the previous checkpoint):

```bash
# Build a warm-start checkpoint from the previous stage's model
python source/cyclotron/cyclotron/tasks/getup/agents/warm_start.py \
    --src <previous-run-dir>/model_<N>.pt --run_dir warmstart_<name>

# Resume training into the next stage from that warm-start
./cyclotron.sh --train \
    --task Asimov1-GetUp-StageB-v0 --num_envs 4096 --headless \
    --resume --load_run warmstart_<name> --checkpoint model_warmstart.pt
```

Repeat the same two steps for `Asimov1-GetUp-StageB2-v0` and
`Asimov1-GetUp-StageB2R-v0`, each warm-started from the checkpoint the
previous stage produced.

**Evaluate a checkpoint:**

```bash
python scripts/getup/evaluate.py \
    --task Asimov1-GetUp-StageB2R-Play-v0 --checkpoint <run>/model_<N>.pt \
    --num_episodes 50 --output_dir <output-dir> --headless --enable_cameras
```

**Record per-position videos:**

```bash
python scripts/getup/record_videos.py \
    --task Asimov1-GetUp-Play-v0 --checkpoint <run>/model_<N>.pt \
    --categories supine,prone,mid_fall --output_dir <output-dir> \
    --headless --enable_cameras
```

**Run the get-up + walk demo:**

```bash
python scripts/getup/play_combined.py \
    --getup_checkpoint <getup-run>/model_<N>.pt --walk_checkpoint <walk-run>/model_<N>.pt \
    --num_envs 4 --video --headless --enable_cameras
```

**Export to ONNX** (for firmware / deployment):

```bash
python scripts/getup/export_onnx.py \
    --task Asimov1-GetUp-Play-v0 --checkpoint <run>/model_<N>.pt --headless
```

**Check it in MuJoCo** (the second physics engine):

```bash
python -m scripts.getup.sim2sim.run_sim2sim \
    --mjcf <path-to-asimov_1.xml> --mode getup --onnx <run>/exported/policy.onnx \
    --categories supine,prone,side_left,side_right,sitting,kneeling,mid_fall,standing
```

## Safety note

This policy has only been tested in simulation — real-robot behavior is
unverified. If you try it on hardware, start on a harness or gantry, with
reduced motor limits, and follow the team's hardware safety guidance.
