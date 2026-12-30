# Code changes since training

These checks apply to [`--play`](play.md) and [`--export`](export.md),
and therefore to [`--share`](share.md), which exports before uploading.

`--play` rebuilds the policy from the code you have checked out now, so a run
trained with different code can load wrongly or behave differently. `--export`
first sets the policy settings back to the ones the run saved in `env.yaml` and
`agent.yaml`, like a restart of the run, with no overrides (see
[What `--export` does](export.md#what---export-does)), but the code behind
them, such as the observation functions, is still the current one. Both load
the robot model the run was trained with (see [The robot model](#the-robot-model)).
Training therefore writes `params/code_state.yaml` next to
`env.yaml` and `agent.yaml`, with only what the checks below use or a reader
needs to find the training code again:

- for cyclotron, each of its submodules, and the Isaac Lab checkout and
  editable packages it imports: the git commit, branch and remote, whether
  there were uncommitted changes, whether the commit was on a remote branch,
  and the patch holding the uncommitted changes (see
  [Committed code](#committed-code)); plus the `isaacsim`, `isaaclab`,
  `rsl-rl-lib` and `torch` versions (recorded, not compared);
- the robot model: its URDF's sha256, the commit of the repository it
  comes from, and whether the URDF is committed there (`robot_model`);
- the sha256 of the code behind the policy's network: every module of
  rsl_rl's `models` and `modules`, and a custom network's own module
  (`actor_code`);
- the joints and gains the policy's settings resolved to on that robot model:
  each action joint in order with its scale, offset, clip, stiffness and
  damping, and the joints or bodies each observation term reads
  (`policy_io`);
- the sha256 of the `env.yaml` and `agent.yaml` written next to it: they are
  the record of how the run was trained, so `--export` and `--share` refuse a
  run whose files no longer match (edited by hand, or deleted).

It holds hashes and names, not code or local paths.

## Committed code

A run can only be rebuilt from its record if its code is in commits. Training
therefore checks, before Isaac Sim starts, that **cyclotron and its
checked-out submodules** (such as `third_party/asimov-1`) have nothing
uncommitted:

- changed files, and new files that aren't ignored, count;
- files in `.gitignore` never count, so private local files are fine;
- the commit doesn't need to be pushed. Training prints a note when it isn't
  on any remote branch.

When something is uncommitted, training lists it and asks:

```
[INFO] The code this run trains with has uncommitted changes:
  cyclotron (main @ 8872e0a):
     M source/cyclotron/cyclotron/tasks/locomotion/mdp/rewards.py
    ?? source/cyclotron/cyclotron/tasks/locomotion/lower_body_env_cfg.py
Commit them to a new branch exp/Asimov1-Velocity-AMP-v0/2026-12-08_10-15-02, on top of your current commit? Your branch, staging area and files stay as they are, and files in .gitignore are left out. [y/N]
```

Answering `y` makes a **snapshot**. The working tree is committed on top of
your current commit, to a new branch `exp/<task>/<timestamp>`, in each
repository with changes. Cyclotron's snapshot points at the submodules'
snapshots. Your checkout stays exactly as it was: same branch, same staging
area, same files. The run records the snapshot as its code. Push the branch
(`git push origin exp/...`, in each repository named) to share it.

The question needs a terminal. Runs without one, such as `--distributed`
runs, background jobs and scripts, stop with the list unless they pass one of
these flags:

| Flag | What it does |
| --- | --- |
| `--snapshot` | Makes the snapshot without asking. |
| `--allow-dirty` | Trains with the changes uncommitted. The run saves them as patches (below), and its commits alone don't give its code back. |

New files over 50 MB stop a snapshot. They are data, not code. Add them to
`.gitignore`, commit them yourself, or use `--allow-dirty`.

The Isaac Lab checkout and editable packages never stop training. Their
uncommitted changes get a warning and are saved as patches.

### What `code_state.yaml` records per repository

```yaml
cyclotron:
  commit: 4f0c2d1...        # the snapshot, when training made one
  branch: exp/Asimov1-Velocity-AMP-v0/2026-12-08_10-15-02
  remote: git@github.com:menloresearch/cyclotron.git
  dirty: false              # uncommitted changes when the run was recorded
  pushed: false             # on a remote branch, as the checkout last fetched them
  snapshot_of: {commit: 8872e0a..., branch: main}
submodules:
  third_party/asimov-1: {commit: ..., branch: ..., remote: ..., dirty: false, pushed: true}
  third_party/IsaacLab: {commit: e3f7d9f..., initialized: false}   # not checked out
dependencies:
  isaaclab: {commit: 81c0d4d..., branch: user/ariel/upperbody-ik, remote: ..., dirty: true, pushed: false,
             patch: {file: git/isaaclab.patch, sha256: ...}}
```

- `dependencies` names where Isaac Lab is imported from, and any of
  `isaacsim`, `isaaclab`, `rsl-rl-lib` or `torch` installed editable from a git
  checkout. One that is a cyclotron submodule is recorded as
  `{submodule: <path>}`.
- `isaaclab_commit` is still written for older readers.
- `robot_model.urdf_tracked` is false when the URDF isn't committed, unchanged,
  in a repository: for example a copy outside asimov-1, or a new file there that
  was never committed. Such a model can't be fetched by commit.

### Patches

A repository with uncommitted changes gets a `patch` entry: a file in the
run's `git/` folder (`git/cyclotron.patch`, `git/asimov-1.patch`,
`git/isaaclab.patch`) and its sha256. The patch holds every uncommitted change,
new and binary files included. Ignored files aren't in it, and neither are new
files over 50 MB; `patch_left_out` counts those. To rebuild the code:

```bash
git checkout <commit>
git apply <run>/git/cyclotron.patch
```

Do the same in each submodule, at its recorded commit with its own patch.
Patches stay in the run folder: `--export` never copies them, and `--share`
never uploads them. `code_state.yaml` only names them.

The `git/*.diff` files next to them are rsl_rl's own record. They hold only
changes to files git already tracks.

### Export and share

`--export` reports which repositories had uncommitted changes, and which
commits aren't on any remote branch. For the latter it checks this machine's
checkouts again, so a commit pushed since training no longer counts. Neither
is a stop, even with `--strict`.

`--share` publishes such runs, tagged: the model card gets the Hub tag
`code-uncommitted` or `code-unpushed`, plus a line naming the repositories (see
[share.md](share.md)).

## Code changes the checks catch

Before loading a checkpoint, export and play compare the run with the current
code and print what changed:

- **Policy settings**: what the policy sees and does. That is the actor's
  observation terms (order, functions, parameters, scales, clipping, history),
  the actions, the robot's default pose and actuators, the control rate and
  the actor network. For `--play` each difference is named by its Hydra
  override path, for example
  `env.observations.policy.base_ang_vel.scale: 0.25 -> 0.5`, so you can pass
  the trained value back on the command line. `--export` has set them back
  already, so for it a saved setting that still differs means the current
  code changes it while building, and stops the export; settings the run
  didn't save (added to the code since training) are warnings. Critic and
  AMP inputs, rewards, events, terrain, command ranges and observation noise
  are not compared: they only shape training, and the play tasks change some
  of them.
- **Joints and gains**: what the settings resolve to on the robot model the
  current code loads, compared with `policy_io`, one line per joint
  (`action joint 4: left_knee -> left_hip_pitch`). Settings that name joints
  by pattern reach other joints, or other gains, when the robot model
  changes, and no later check notices. `--export` always stops on these
  (check 10c in [export.md](export.md#after-building-the-environment)).
- **Robot model**: whether the URDF loaded has the recorded sha256 (check
  10d). It does unless the run's own robot model couldn't be loaded; see
  [The robot model](#the-robot-model).
- **Network code**: the modules in `actor_code` that changed. The weights
  still load and the ONNX file agrees with the changed code, so this is the
  only way to notice (check 11).

  Nothing else is compared: not the rest of this package, Isaac Lab or the
  package versions. Runs trained before `code_state.yaml` existed have only
  the commit rsl_rl logged in the run's `git/` folder, used to name the
  commit to check out.

Code changes are warnings, since experiments change code on purpose; add
`--strict` to stop instead. `--export` stops on changed joints and gains
without it. A checkpoint whose policy no longer fits the
network always stops, for example because an observation term was added and
the input size changed. For `--play`, so does a changed actor class or
activation, which would load the old weights but compute something else;
`--export` takes those from the run's `agent.yaml`, so they can't change.
[Examples, check by check](export.md#examples-check-by-check) shows what
each export check catches.

Export and play load only the policy from the checkpoint. The critic and the
AMP discriminator are only used in training, so a run whose critic saw extra
privileged inputs still exports and plays.

### Runs trained on Isaac Lab 2.x

Cyclotron moved from Isaac Lab 2.3 (Isaac Sim 5.1, rsl_rl 5.0.1) to Isaac Lab
3.0 (Isaac Sim 6.2, rsl_rl 5.5.1). Runs trained before still play and export:

- actuator limits saved under their Isaac Lab 2.x names (`effort_limit`,
  `effort_limit_sim`, `velocity_limit`, `velocity_limit_sim`) are read as the
  3.0 ones (`actuator_effort_limit`, `joint_effort_limit`, ...);
- settings Isaac Lab 3.0 and rsl_rl 5.5 added to the compared sections are not
  reported as settings the run didn't save while they keep the old behaviour:
  no observation delay (`delay_min_lag`, `delay_max_lag`, `delay_hold_prob`),
  each term's history kept together (`history_order: term`), and the clamp on
  the training distribution's standard deviation (`std_range`);
- the network code check reports rsl_rl's `models` and `modules` as changed.
  That is a warning, so `--export` and `--play` go ahead, and the exported
  files are still checked against the checkpoint; `--strict`, and therefore
  `--share`, stop, so share such a run from the commit it was trained with.

## The robot model

Export and play simulate the robot model the run was trained with, not
necessarily the one your checkout pins: a policy trained on older joint
ranges, masses or meshes is evaluated on those. When the URDF the current code
loads has another sha256 than `robot_model` in `code_state.yaml` records, they
fetch the model folder the URDF sits in (`sim-model/`, with its meshes) at the
recorded commit of the recorded repository into cyclotron's cache, and load it
from there (the first line only when it isn't cached yet):

```
[INFO] Fetching menloresearch/asimov-1 @ 732cc60 ...
[INFO] Robot model: sim-model/urdf/asimov_1.urdf @ 732cc60 (as trained)
```

When the checkout's URDF already has the recorded sha256, it is loaded as it
is: `[INFO] Robot model: <the checkout's URDF> (same URDF and motors.yaml as trained)`. The
model folder's `motors.yaml` must have its recorded sha256 too, when the run
recorded one (runs from before `motors.yaml` record none). Only these two files
are known to match then, since their sha256 are all the run records of the
model; meshes changed without them would go unnoticed. The cache is
`$CYCLOTRON_CACHE_DIR`, else `$XDG_CACHE_HOME/cyclotron`, else
`~/.cache/cyclotron`; each model is in
`robot-models/<owner>__<repo>/<commit>__<model folder>/`, readable by the
other users of a shared cache. Only that commit and its trees, and the files
of its model folder and at the repository's root, are downloaded, and only
those your `third_party/asimov-1` checkout doesn't already have, so a model it
was checked out at before is loaded without a network. The run records the
repository without its host, so it is fetched from
`github.com/<owner>/<repo>`; the commit hash and the URDF's sha256 still guard
what is loaded. A model is fetched once and checked against the
recorded sha256 before every use; a cached copy whose URDF no longer matches
is refused, never fetched over (delete its folder to fetch it again).

The run's model can't be loaded when the run records no commit (its URDF
wasn't in git), when the model repository had uncommitted changes at training
(the commit alone isn't the model), or when the fetch fails, for example
offline. Export and play then load the current model, as before, and the
robot model warning (check 10d) says why and how to supply the model (at once,
as a warning, when the current model's URDF is missing too, since building the
environment then stops first):

```
[WARNING] The robot model changed since training: sim-model/urdf/asimov_1.urdf @ 732cc60 (sha256 bcd9a911c193) -> …
  The robot model the run was trained with couldn't be loaded: fetching menloresearch/asimov-1 @ 732cc60 failed (…). To load it, set ASIMOV_1_MODEL_DIR=<the sim-model folder of menloresearch/asimov-1 @ 732cc60>.
```

`ASIMOV_1_MODEL_DIR`, when set, names the robot model to load: export and play
load it as they always have and check 10d compares it with the run's. To watch
a run on the current robot model instead, pass `--current_robot_model` to
`--play`; it then warns that the robot model changed, as before. A URDF named
by the Hydra override `env.scene.robot.spawn.asset_path=<urdf>` is loaded as
it is too.
