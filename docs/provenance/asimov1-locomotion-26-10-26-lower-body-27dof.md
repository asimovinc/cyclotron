# Provenance: `Menlo/asimov1-locomotion-26-10-26-lower-body-27dof`

This branch (`repro/lower-body-27dof-2026-10-26`) is the reconstructed code state of the run
`2026-10-26_18-59-36_lower_body_27dof_4gpu_4096`, published as
[Menlo/asimov1-locomotion-26-10-26-lower-body-27dof](https://huggingface.co/Menlo/asimov1-locomotion-26-10-26-lower-body-27dof)
(HF revision `f6a20fffeed1acabc6aac2a6df80dcf748df14aa`).

Its code is commit `33d4d60` ("add lowerbody policy cfg with 6dof arm and new IMU mounting",
first commit of `user/ariel/lowerbody-27dof-payload`); this note is the only addition.

## Why the uploaded `code_state.yaml` is not enough

The upload records:

```yaml
cyclotron:
  commit: ed938b4f51b156e944d5879db6f7dc7662a76db5
  branch: user/ariel/lowerbody-27dof
  dirty: true
```

`ed938b4` is `main` ("User/jiaqi/benchmarking (#19)") and contains no 27-DOF lower-body task. The branch had
no commits of its own when the run was launched, so all of the task's code was in the uncommitted changes,
which `code_state.yaml` does not store. The run was launched at 18:59:36 and `33d4d60`, which branches from
`ed938b4`, was committed at 19:08:20 UTC the same day.

## Evidence that `33d4d60` is the training code

| Check | Result |
| --- | --- |
| `env.yaml`, `agent.yaml` sha256 vs `code_state.yaml` `run_configs` | match |
| Task `Asimov1-Velocity-LowerBody-27Dof-AMP-v0`, `experiment_name`, `run_name` | defined by `33d4d60` (`tasks/locomotion/__init__.py`, `agents/rsl_rl_ppo_cfg.py`, `scripts/train_asimov_lower_body_27dof_4gpu.sh`); absent at `ed938b4` |
| Upper-body motion settings (weights, timings, speed, margins, waist yaw range, jitter, pose presets) | `env.yaml` equals `lower_body_27dof_amp_env_cfg.py` at `33d4d60` |
| HF `README.md` | byte-identical to `docs/model_cards/.../README.md` in `418714d` (same branch), whose `scripts/share_lower_body_27dof.sh` uploads this run |
| `robot_model.sha256` `03a5e87…` | equals `ASIMOV_1_27DOF_MODEL` in `33d4d60`: `menloresearch/asimov-1@96a6807`, `sim-model/asimov_1_27dof/urdf/asimov_1_27dof.urdf`; fetched with `robot_model.materialize`, hash verified |
| `actor_code` (10 `rsl_rl.models` / `rsl_rl.modules` hashes) | all equal the unmodified `rsl-rl-lib==5.0.1` wheel from PyPI |

`robot_model.repo` / `commit` are null in the upload because the URDF was loaded from cyclotron's cache
(`~/.cache/cyclotron/robot-models/...`), which git does not track. The `third_party/asimov-1` submodule pinned
here (`732cc60`) has no 27-DOF URDF, so `asimov_1_27dof_urdf_path()` falls back to that cache, as on the
training host.

## Reconstructed code state

```yaml
cyclotron:
  commit: 33d4d60  # repro/lower-body-27dof-2026-10-26, minus this note
  base: ed938b4f51b156e944d5879db6f7dc7662a76db5
robot_model:
  repo: menloresearch/asimov-1
  commit: 96a6807c163e4e6cabdc124eefcc45b0ae2cb57a
  urdf_filepath: sim-model/asimov_1_27dof/urdf/asimov_1_27dof.urdf
  sha256: 03a5e87ac971b944cbc1a36cbdada9ed3b6d9aeb2ba519df91eefd8fea86b46c
amp_motion: source/cyclotron/cyclotron/tasks/locomotion/motions/asimov_1_walking.npz  # git-tracked
packages:
  isaacsim: 5.1.0.0
  isaaclab: 0.54.4  # recorded commit 81c0d4d, see below; submodule pin b0542fe is also 0.54.4
  rsl-rl-lib: 5.0.1  # verified via actor_code
  torch: 2.7.0+cu128
```

## What cannot be recovered

- **The exact uncommitted diff.** Nothing stored it, so `33d4d60` matching the launched tree is inferred,
  not proven: anything edited in the nine minutes between launch and commit would not show. Every value
  checked above agrees.
- **Isaac Lab `81c0d4d52f9158d3a3c2064dca78241ebe75c378`.** It is in neither `isaac-sim/IsaacLab` nor
  `menloresearch/IsaacLab`, so it was a local commit on the training host. The submodule pin `b0542fe`
  carries the same version (0.54.4) and the same `rsl-rl-lib==5.0.1` pin, but local changes in `81c0d4d`
  are unknown. Recover it from that host's Isaac Lab checkout (`git -C <isaaclab> show 81c0d4d`) if needed.

## Re-running

Install per `INSTALL.md` with the package versions above, then:

```bash
git checkout repro/lower-body-27dof-2026-10-26
git submodule update --init third_party/asimov-1
scripts/train_asimov_lower_body_27dof_4gpu.sh   # 4 GPUs x 4096 envs, seed 42, 10000 iterations
```

The original run used four GPUs; a different count changes the total environment count and the result.
