# Advanced Install

Use this instead of `quick_install.sh` if you already have your own Isaac
Lab checkout you want to reuse, want conda instead of uv, or just want to
understand what each install step does. Pick one of the two approaches
below; both end with the same "Install this extension" step.

**Contents**
- [Using your own Isaac Lab checkout](#using-your-own-isaac-lab-checkout)
- [Install with uv](#install-with-uv)
- [Install with conda and pip](#install-with-conda-and-pip)
- [First launch](#first-launch)
- [Robot model](#robot-model)
- [Install this extension](#install-this-extension)

### Using your own Isaac Lab checkout

If you already have Isaac Lab cloned somewhere, skip the
`git submodule update --init third_party/IsaacLab` step in whichever
approach you follow below, and substitute your own path wherever
`third_party/IsaacLab` appears (for example,
`(cd /path/to/your/IsaacLab && ./isaaclab.sh -i 'rl[rsl-rl]')`). Everything
else — the environment setup, the robot model, and installing this
extension — stays the same. This project pins RSL-RL 5.5.1 and expects
Isaac Lab 3.0.0 with Isaac Sim 6.2 and Python 3.12; other versions may not be
compatible.

### Install with uv

These steps target Ubuntu 22.04+ (x86_64), with
[uv](https://docs.astral.sh/uv/) and an NVIDIA driver 580.65 or newer (CUDA 13)
installed. Isaac Sim and its dependencies take about 26 GB.

1. Install build tools needed to compile some Isaac Lab dependencies, and
   `libglu1-mesa`, which Isaac Sim's `omni.iray` extension needs at runtime:

   ```bash
   sudo apt-get update && sudo apt-get install -y cmake build-essential libglu1-mesa
   ```

2. Fetch Isaac Lab, pinned to a known-working commit (skip this if using
   your own checkout — see above):

   ```bash
   git submodule update --init third_party/IsaacLab
   ```

3. Create a Python 3.12 virtual environment and activate it. `--seed`
   installs `pip` into the venv, since Isaac Lab's own installer shells out
   to it:

   ```bash
   uv venv --seed --python 3.12
   source .venv/bin/activate
   ```

4. Install Isaac Sim and CUDA-enabled PyTorch into the active environment:

   ```bash
   uv pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com \
       --index-strategy unsafe-best-match --prerelease=allow
   uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
   ```

5. Install Isaac Lab with its RSL-RL extras in editable mode from the
   checkout, plus `rsl-rl-lib`, and MoviePy for `--video`:

   ```bash
   (cd third_party/IsaacLab && ./isaaclab.sh -i 'rl[rsl-rl]')
   # --video records with MoviePy, which Isaac Lab doesn't install by default.
   uv pip install "moviepy>=1.0.3,<2.0.0.dev0"
   ```

See the
[official installation guide](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html)
for prerequisites and troubleshooting.

### Install with conda and pip

These steps target Ubuntu 22.04+ (x86_64), with Conda and an NVIDIA driver
580.65 or newer (CUDA 13) installed.

1. Install build tools needed to compile some Isaac Lab dependencies, and
   `libglu1-mesa`, which Isaac Sim's `omni.iray` extension needs at runtime:

   ```bash
   sudo apt-get update && sudo apt-get install -y cmake build-essential libglu1-mesa
   ```

2. Fetch Isaac Lab, pinned to a known-working commit (skip this if using
   your own checkout — see above):

   ```bash
   git submodule update --init third_party/IsaacLab
   ```

3. Create a Python 3.12 conda environment and activate it:

   ```bash
   conda create -n env_isaaclab python=3.12 -y
   conda activate env_isaaclab
   python -m pip install --upgrade pip
   ```

4. Install Isaac Sim and CUDA-enabled PyTorch into the active environment:

   ```bash
   python -m pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
   python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
   ```

5. Install Isaac Lab with its RSL-RL extras in editable mode from the
   checkout, plus `rsl-rl-lib`, and MoviePy for `--video`:

   ```bash
   (cd third_party/IsaacLab && ./isaaclab.sh -i 'rl[rsl-rl]')
   # --video records with MoviePy, which Isaac Lab doesn't install by default.
   python -m pip install "moviepy>=1.0.3,<2.0.0.dev0"
   ```

Keep `env_isaaclab` active for the remaining steps. See the
[official installation guide](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html)
for prerequisites and troubleshooting.

### First launch

The first run of Isaac Sim asks you to accept the NVIDIA Omniverse EULA (set
`OMNI_KIT_ACCEPT_EULA=yes` to accept it non-interactively) and can take over
ten minutes while it sets up its extensions.

### Robot model

The `asimov-1` submodule provides the robot's URDF and meshes at
`third_party/asimov-1/sim-model`; the robot configuration uses this location
by default, so no path changes are needed. Its repository is large (mostly
unrelated CAD/fabrication files), so this fetches only the `sim-model`
subtree by setting up a sparse checkout before checking out the pinned commit:

```bash
git clone --filter=blob:none --no-checkout https://github.com/menloresearch/asimov-1.git third_party/asimov-1
git -C third_party/asimov-1 sparse-checkout set sim-model
git -C third_party/asimov-1 checkout "$(git rev-parse HEAD:third_party/asimov-1)"
git submodule absorbgitdirs third_party/asimov-1
git submodule init third_party/asimov-1
```

After a pull that moves the pinned commit, update the checkout, which stays
sparse, with `git submodule update third_party/asimov-1`; until then training
uses the model checked out before.

The robot model is the only source of the robot's hardware parameters;
cyclotron holds none (see `source/cyclotron/cyclotron/hardware_model.py`). A
model folder holds:

| File | What training takes from it |
|---|---|
| `urdf/asimov_1_25dof.urdf` | links, inertia, joint position/effort/velocity limits, and each actuated joint's motor (`<joint ... motor="EC-A4310-P2-36">`); the spawn height, from the kinematics and the foot collision geometry at the default pose |
| `motors.yaml` | each motor's armature and Coulomb friction, written into the actuator groups per joint |
| meshes | as the urdf names them |

Training stops with a message naming the problem when an actuated joint names
no motor, `motors.yaml` doesn't list a motor or a spec, an actuator group sets
a joint limit (the urdf's are used), a joint has no actuator group, or the
urdf's ankle joints don't sit where the parallel-ankle linkage model was
fitted. PD gains, delays and the default pose are the controller and training
choices, and stay in cyclotron.

To use a robot model stored elsewhere, set `ASIMOV_1_MODEL_DIR` to a model
folder holding `urdf/asimov_1_25dof.urdf` and `motors.yaml`. This is also
needed for non-editable installs, since the default path is resolved relative
to this repository's checkout:

```bash
export ASIMOV_1_MODEL_DIR=/path/to/asimov-1/sim-model
```

Until asimov-1 publishes `motors.yaml`, train on the hardware repository's
model directly. Its 25-DOF urdf is built from the stored 27-DOF one, so it is
an untracked file and the run records the hardware commit as dirty:

```bash
python3 /path/to/hardware/projects/asimov-1/sim/derive_25dof.py
export ASIMOV_1_MODEL_DIR=/path/to/hardware/projects/asimov-1/sim
```

Without it, `--export` and `--play` load the robot model each run was trained
with, fetching an older one into cyclotron's cache when needed (see
[The robot model](docs/code-changes-since-training.md#the-robot-model)); with
it set, they load the model it names, and warn when that isn't the run's.

### Install this extension

With the environment from either approach above still active, install this
extension in editable mode:

```bash
./cyclotron.sh --install
```

### Viewing and benchmarking only (optional)

You do not need Isaac Lab, Isaac Sim, torch or a training GPU to use
`--view` and `--benchmark`. Install Python 3.10+ and
[Node.js 20+](https://nodejs.org) (including npm), then from the repo root:

```bash
python -m venv .venv-eval
source .venv-eval/bin/activate
python -m pip install -r requirements-eval.txt
./cyclotron.sh --view <org>/<model>
```

Skip the separate environment if using the full training installation.
`cyclotron.sh` runs `python` (an active environment's), or `python3` where
there is no `python`; `PYTHON_EXE=/path/to/python` selects another interpreter. The entry scripts
also work directly: `python scripts/view.py ...` and
`python scripts/benchmark.py ...`; no editable package install is necessary.

Cyclotron uses Python for orchestration and all Hugging Face operations.
HPV still needs Node for its server and benchmark runner; the UI runs in the
browser. There is no TUI. Cyclotron checks Node's version but does **not**
install Node or silently install missing Python packages.

On first use, cyclotron automatically fetches the pinned
`third_party/humanoid-policy-viewer` submodule and runs `npm ci`. Viewing
and running benchmarks also fetch HPV's robot assets; the first benchmark
run installs Playwright Chromium. These downloads require network access.
If Chromium reports missing Linux system libraries, follow Playwright's
installation guidance; cyclotron does not run privileged OS installers.

When cyclotron's submodule pin changes, the next use updates a clean HPV
checkout, moves its Asimov 1 robot model to the commit that HPV pins (with
HPV's `scripts/init-asimov-1.sh`) and refreshes its npm dependencies. Local
changes are left alone with a warning. Inspection for publication needs npm dependencies, but not
robot assets or Chromium. See [viewing](docs/view.md) and
[benchmarking/publication](docs/benchmark.md) for storage and commands.
