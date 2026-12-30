"""Record what a run was trained with, and check it before ``--export`` and ``--play`` use the run.

Training writes ``params/code_state.yaml`` with only what those checks use, plus where to find the code again:

- ``cyclotron``: the git commit, branch, remote, dirty flag and pushed flag of the cyclotron repository, to name the
  code to check out;
- ``submodules``: the same for each of cyclotron's submodules (keyed by path);
- ``dependencies``: the same for the repository Isaac Lab is imported from, and for any of ``PACKAGES`` installed
  editable from a git checkout; one that is a cyclotron submodule only names it;
- ``isaaclab_commit`` and ``packages`` (installed versions), for the record;
- ``robot_model``: the robot model's name, repository, urdf path, sha256 of the urdf and of its ``motors.yaml``,
  commit, dirty flag and whether the urdf is committed unchanged in that repository (``urdf_tracked``);

A repository with uncommitted changes (``dirty``) also gets ``patch``: the file in the run's ``git/`` folder holding
them, new files included, and its sha256. The patches stay in the run folder: ``code_state.yaml`` names files and holds
hashes, never code, so it can be shared.

Before training starts, ``prepare_training_code`` requires cyclotron and its submodules to be committed: it offers to
commit the working tree to a new branch (a snapshot that leaves the checkout as it is), or trains with ``--allow-dirty``.

- ``actor_code``: the sha256 of the modules behind the network the run deploys;
- ``policy_io``: the joints, gains and offsets the policy's inputs and outputs resolve to (``policy_io``);
- ``run_configs``: the sha256 of the ``env.yaml`` and ``agent.yaml`` written next to it, so editing them shows.

Plain Python with no Isaac Lab imports, so it can run without Isaac Sim and in tests.
"""

from __future__ import annotations

import glob
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from urllib.parse import unquote, urlparse
from xml.etree import ElementTree

import yaml

from cyclotron.hardware_model import motors_path
from cyclotron.policy_io import policy_io_differences
from cyclotron.run_config import (
    RUN_CONFIGS,
    interface_differences,
    load_run_configs,
    normalize_config,
    policy_interface,
)

CODE_STATE_FILE = "code_state.yaml"
PACKAGES = ("isaacsim", "isaaclab", "rsl-rl-lib", "torch")
# The rsl_rl packages behind a deployed network: the models, and the layers, normalization and distributions they are
# built from. Exporting a policy runs nothing else of the library.
ACTOR_CODE_PACKAGES = ("rsl_rl.models", "rsl_rl.modules")
# Where a run keeps the patches of its uncommitted changes, relative to the run folder.
PATCH_DIR = "git"
# New files bigger than this are left out of a patch, and stop a snapshot: they are data, not code, and would bloat git.
LARGE_FILE_BYTES = 50 * 1024 * 1024
# Branches that training's snapshots of uncommitted code are committed to: exp/<task>/<timestamp>.
SNAPSHOT_BRANCH_PREFIX = "exp"

# -- Recording at training time -----------------------------------------------------------------------------------


def package_dir() -> str:
    """Folder of the installed cyclotron package: the code the tasks are actually imported from."""
    import cyclotron

    return os.path.dirname(os.path.abspath(cyclotron.__file__))


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _run_git(cwd: str, *args: str, env: dict | None = None) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True, timeout=300, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _git(cwd: str, *args: str, env: dict | None = None) -> str | None:
    """Run git in ``cwd``; return its output, or None if git is missing or fails (e.g. not a repository)."""
    result = _run_git(cwd, *args, env=env)
    return result.stdout.strip() if result is not None and result.returncode == 0 else None


def _git_or_raise(cwd: str, *args: str, env: dict | None = None) -> str:
    """``_git`` for steps that must not fail silently: raises ``RuntimeError`` with git's own message."""
    result = _run_git(cwd, *args, env=env)
    if result is None or result.returncode != 0:
        detail = result.stderr.strip() if result is not None else "git could not be run"
        raise RuntimeError(f"git {' '.join(args[:2])} in {cwd} failed: {detail}")
    return result.stdout.strip()


def _without_credentials(url: str | None) -> str | None:
    # https://user:token@github.com/org/repo.git -> https://github.com/org/repo.git. Everything up to the last @ before
    # the host's slash goes, since git takes a password with a raw @ in it (https://user:p@ss@host).
    return re.sub(r"^([a-z+]+://)[^/]*@", r"\1", url) if url else url


def _tracked_root(path: str) -> str | None:
    """Root of the git repository that tracks ``path`` (a file or folder), or None when git doesn't track it."""
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    # A package installed into site-packages can sit inside a repository without being tracked by it.
    if _git(folder, "ls-files", "--error-unmatch", os.path.basename(path) if folder != path else ".") is None:
        return None
    return _git(folder, "rev-parse", "--show-toplevel")


def _new_files(root: str) -> list[str]:
    """Files in ``root`` that git doesn't track and doesn't ignore, as paths from the root."""
    listed = _git(root, "ls-files", "-z", "--others", "--exclude-standard")
    return [path for path in (listed or "").split("\0") if path]


def _large_new_files(root: str) -> list[str]:
    return [
        p
        for p in _new_files(root)
        if os.path.isfile(os.path.join(root, p)) and os.path.getsize(os.path.join(root, p)) > LARGE_FILE_BYTES
    ]


def _working_tree(root: str, gitlinks: dict[str, str] | None = None) -> tuple[str | None, list[str]]:
    """The git tree of ``root``'s working tree as ``git add -A`` sees it: tracked files as they are now, new files that
    aren't ignored, deleted ones gone. Built in a copy of the index, so the repository's own staging area is untouched;
    it only adds the file contents to git's object store. ``gitlinks`` sets submodule commits ({path: commit}) in place
    of their checked-out HEADs. Returns the tree (None if git failed) and the new files left out as too large."""
    large = _large_new_files(root)
    index = _git(root, "rev-parse", "--path-format=absolute", "--git-path", "index")
    with tempfile.TemporaryDirectory(prefix="cyclotron-index-") as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": os.path.join(tmp, "index")}
        if index and os.path.isfile(index):
            # The real index's file stats spare re-reading every unchanged file.
            shutil.copyfile(index, env["GIT_INDEX_FILE"])
        elif _git(root, "read-tree", "HEAD", env=env) is None:
            return None, large
        excluded = [f":(exclude,literal){path}" for path in large]
        if _git(root, "add", "-A", "--", ".", *excluded, env=env) is None:
            return None, large
        for path, commit in (gitlinks or {}).items():
            if _git(root, "update-index", "--add", "--cacheinfo", f"160000,{commit},{path}", env=env) is None:
                return None, large
        return _git(root, "write-tree", env=env), large


def _pushed(root: str, commit: str | None) -> bool | None:
    """Whether ``commit`` is on a remote-tracking branch, as this checkout last fetched them (no network); None when
    unknown. A repository without remotes has nothing pushed."""
    if not commit:
        return None
    remotes = _git(root, "remote")
    if remotes is None:
        return None
    if not remotes:
        return False
    refs = _git(root, "for-each-ref", "--contains", commit, "--count=1", "--format=%(refname)", "refs/remotes")
    return None if refs is None else bool(refs)


def _write_patch(root: str, commit: str, tree: str, patch_dir: str, name: str) -> str | None:
    """Write the changes from ``commit`` to ``tree`` as ``<patch_dir>/<name>.patch``, which ``git apply`` applies on a
    checkout of ``commit``; return its path, or None when there is nothing to write or git failed. Submodule pointers
    are left out: each submodule has its own record."""
    os.makedirs(patch_dir, exist_ok=True)
    path = os.path.join(patch_dir, f"{name}.patch")
    args = ["diff", "--binary", "--full-index", "--no-color", "--no-ext-diff", "--no-renames"]
    args += ["--src-prefix=a/", "--dst-prefix=b/", "--ignore-submodules=all", commit, tree]
    try:
        with open(path, "wb") as f:
            result = subprocess.run(["git", "-C", root, *args], stdout=f, stderr=subprocess.PIPE, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        result = None
    if result is None or result.returncode != 0 or os.path.getsize(path) == 0:
        os.remove(path)
        return None
    return path


def _repo_record(
    root: str,
    name: str,
    patch_dir: str | None = None,
    snapshot: dict | None = None,
    gitlinks: dict[str, str] | None = None,
) -> dict:
    """Commit, branch, remote, dirty and pushed flags of the repository at ``root``.

    ``dirty`` covers the whole repository: changed files and new ones that aren't ignored count, ignored ones don't,
    and neither do changes inside submodules (they have their own record). None when git failed: unknown, not clean.
    With ``patch_dir``, uncommitted changes are written to ``<patch_dir>/<name>.patch`` and recorded as ``patch``
    (path from the run folder and sha256), with ``patch_left_out`` counting new files too large to include.
    ``snapshot`` ({commit, branch, of}) is a commit training made of the working tree: it is recorded in place of HEAD,
    with ``snapshot_of`` naming the HEAD it was made on, and ``gitlinks`` the submodule commits it points at.
    """
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    commit = snapshot["commit"] if snapshot else _git(root, "rev-parse", "HEAD")
    record = {
        "commit": commit,
        "branch": snapshot["branch"] if snapshot else (None if branch == "HEAD" else branch),
        "remote": _without_credentials(_git(root, "remote", "get-url", "origin")),
        "dirty": None,
        "pushed": _pushed(root, commit),
    }
    if snapshot:
        record["snapshot_of"] = snapshot["of"]
    tree, large = _working_tree(root, gitlinks)
    committed = _git(root, "rev-parse", f"{commit}^{{tree}}") if commit else None
    if tree and committed:
        record["dirty"] = tree != committed or bool(large)
        if record["dirty"] and patch_dir:
            path = _write_patch(root, commit, tree, patch_dir, name)
            if path:
                record["patch"] = {"file": f"{PATCH_DIR}/{os.path.basename(path)}", "sha256": _sha256(path)}
            if large:
                record["patch_left_out"] = len(large)
    return record


def _git_state(path: str) -> dict:
    """``_repo_record`` of the repository tracking ``path``, without a patch; all None if git doesn't track it."""
    root = _tracked_root(path)
    if root is None:
        return {"commit": None, "branch": None, "remote": None, "dirty": None, "pushed": None}
    return _repo_record(root, os.path.basename(root))


def _submodules(root: str) -> list[tuple[str, str, bool]]:
    """Each submodule of the repository at ``root``: its path, the commit the repository records for it, and whether
    it is checked out (initialized)."""
    listed = _git(root, "ls-files", "-z", "--stage")
    found = []
    for entry in (listed or "").split("\0"):
        info, _, path = entry.partition("\t")
        fields = info.split()
        if len(fields) == 3 and fields[0] == "160000":
            checked_out = _git(os.path.join(root, path), "rev-parse", "--show-toplevel")
            initialized = checked_out is not None and os.path.realpath(checked_out) == os.path.realpath(
                os.path.join(root, path)
            )
            found.append((path, fields[1], initialized))
    return found


def _editable_root(distribution: str) -> str | None:
    """Root of the git checkout a package is installed editable from (pip's ``direct_url.json``), if any."""
    try:
        info = json.loads(metadata.distribution(distribution).read_text("direct_url.json") or "{}")
    except (metadata.PackageNotFoundError, ValueError, OSError):
        return None
    url = info.get("url", "")
    if not (info.get("dir_info") or {}).get("editable") or not url.startswith("file://"):
        return None
    return _git(unquote(urlparse(url).path), "rev-parse", "--show-toplevel")


def _dependency_roots() -> dict[str, str]:
    """Git checkouts training imports code from besides cyclotron, by package: where Isaac Lab is imported from, and
    each of ``PACKAGES`` installed editable. A checkout that provides several packages is listed once."""
    roots = {}
    isaaclab = importlib.util.find_spec("isaaclab")
    root = _tracked_root(isaaclab.origin) if isaaclab and isaaclab.origin else None
    if root:
        roots["isaaclab"] = root
    for name in PACKAGES:
        root = _editable_root(name)
        if root and os.path.realpath(root) not in {os.path.realpath(r) for r in roots.values()}:
            roots[name] = root
    return roots


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def robot_model_path(env: dict | None) -> str | None:
    """The robot model file a task loads (``scene.robot.spawn.asset_path``), if it is a local file."""
    robot = ((env or {}).get("scene") or {}).get("robot") or {}
    path = (robot.get("spawn") or {}).get("asset_path")
    return path if isinstance(path, str) and os.path.isfile(path) else None


def _repository_name(remote: str | None) -> str | None:
    # https://github.com/menloresearch/asimov-1.git or git@github.com:menloresearch/asimov-1 -> menloresearch/asimov-1
    match = re.search(r"[:/]([^/:]+/[^/:]+?)(?:\.git)?/?$", remote) if remote else None
    return match.group(1) if match else None


def _urdf_robot_name(urdf: str) -> str | None:
    """The ``name`` of the urdf's ``<robot>`` element, or None when the file isn't a urdf with one."""
    try:
        return ElementTree.parse(urdf).getroot().get("name")
    except (OSError, ElementTree.ParseError):
        return None


def _robot_model_record(robot: str) -> dict:
    """The robot model, and where to find it again: the robot's name from the urdf, the model repository
    (``owner/name`` of its origin remote), the urdf's path from that repository's root, its sha256, the repository's
    commit, whether the repository had uncommitted changes (the commit alone isn't the model then), and whether the
    urdf itself is committed, unchanged, in that repository (``urdf_tracked``). A urdf in a repository that doesn't
    track it (one built from a tracked urdf) names that repository's commit, marked dirty: the commit doesn't hold it.
    A urdf outside any repository gets only its file name and sha256s, and ``urdf_tracked`` false. ``motors_sha256`` is
    the sha256 of the model's ``motors.yaml``, None when it has none."""
    folder, name = os.path.split(robot)
    root = _git(folder, "rev-parse", "--show-toplevel")
    # Committed and unchanged since HEAD: the commit alone gives this exact file back.
    tracked = root is not None and _git(folder, "ls-files", "--error-unmatch", "--", name) is not None
    unchanged = tracked and _git(folder, "diff", "--quiet", "HEAD", "--", name) is not None
    # The whole repository, not just the urdf folder: the meshes the urdf loads sit next to it. None when git
    # status failed: unknown, not clean.
    status = _git(root, "status", "--porcelain", "--ignore-submodules=dirty") if root else None
    if tracked:
        path = _git(folder, "ls-files", "--full-name", "--", name)
    elif root:
        path = os.path.relpath(os.path.realpath(robot), os.path.realpath(root)).replace(os.sep, "/")
    else:
        path = name
    if root and not tracked:
        # Also when git ignores the urdf, so status doesn't list it.
        dirty = True
    else:
        dirty = None if status is None else bool(status)
    motors = motors_path(robot)
    return {
        "name": _urdf_robot_name(robot),
        "repo": _repository_name(_git(root, "remote", "get-url", "origin")) if root else None,
        "urdf_filepath": path,
        "sha256": _sha256(robot),
        "motors_sha256": _sha256(motors) if os.path.isfile(motors) else None,
        "commit": _git(root, "rev-parse", "HEAD") if root else None,
        "dirty": dirty,
        "urdf_tracked": unchanged,
    }


def actor_class_name(agent: dict) -> str | None:
    """The ``class_name`` of the network a run deploys: the actor, or the distilled student."""
    model = "student" if agent.get("class_name") == "DistillationRunner" else "actor"
    name = (agent.get(model) or {}).get("class_name")
    return name if isinstance(name, str) else None


def _module_file(module: str) -> str | None:
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None
    return spec.origin if spec and spec.origin and spec.origin.endswith(".py") else None


def actor_code(agent: dict) -> dict[str, str] | None:
    """The sha256 of each module behind the network a run deploys, keyed by module name (``rsl_rl.models.mlp_model``):
    every module of ``ACTOR_CODE_PACKAGES``, and the module of each class the network's class is or inherits from
    outside rsl_rl and PyTorch (a custom network). The rest of the library (the training algorithm, runners, storage,
    utilities) isn't included, so changing it isn't a change to the exported policy.

    None when the agent config names no network class, or the class can't be imported.
    """
    name = actor_class_name(agent)
    if name is None:
        return None
    try:
        from rsl_rl.utils import resolve_callable

        cls = resolve_callable(name)
    except (ImportError, AttributeError, ValueError, TypeError):
        return None
    hashes = {}
    for package in ACTOR_CODE_PACKAGES:
        init = _module_file(package)
        for path in sorted(glob.glob(os.path.join(os.path.dirname(init), "*.py"))) if init else []:
            stem = os.path.basename(path)[: -len(".py")]
            hashes[package if stem == "__init__" else f"{package}.{stem}"] = _sha256(path)
    for module in {c.__module__ for c in cls.__mro__}:
        path = _module_file(module) if module.split(".")[0] not in ("builtins", "torch", "rsl_rl") else None
        if path:
            hashes[module] = _sha256(path)
    return dict(sorted(hashes.items()))


def record_code_state(
    env: dict | None = None,
    loaded_checkpoint: str | None = None,
    package: str | None = None,
    agent: dict | None = None,
    policy_io: dict | None = None,
    patch_dir: str | None = None,
    snapshot: dict | None = None,
):
    """Describe what a run is trained with. It holds hashes and names, not code or local paths, so it can be shared.

    ``env`` is the task's config as a dict, used to find the robot model the task loads. ``agent`` is the agent
    config as a dict, used to find the code of the network the run deploys (``actor_code``). ``policy_io`` is what the
    live environment resolves the policy's inputs and outputs to (``policy_io.resolve_policy_io``). ``patch_dir`` (the
    run's ``git/`` folder) is where the uncommitted changes of each repository are written. ``snapshot`` is what
    ``prepare_training_code`` committed before training, recorded in place of the checkouts' HEADs.
    """
    root = _tracked_root(package or package_dir())
    snapshots = (snapshot or {}).get("commits", {})

    def record(repo_root: str, name: str, gitlinks: dict | None = None) -> dict:
        taken = snapshots.get(os.path.realpath(repo_root))
        taken = {**taken, "branch": snapshot["branch"]} if taken else None
        return _repo_record(repo_root, name, patch_dir, taken, gitlinks)

    state = {}
    submodule_roots = {}
    if root is None:
        state["cyclotron"] = {"commit": None, "branch": None, "remote": None, "dirty": None, "pushed": None}
        state["submodules"] = {}
    else:
        submodules = {}
        for path, commit, initialized in _submodules(root):
            if not initialized:
                submodules[path] = {"commit": commit, "initialized": False}
                continue
            submodule_roots[os.path.realpath(os.path.join(root, path))] = path
            submodules[path] = record(os.path.join(root, path), os.path.basename(path))
        # The submodule commits a snapshot of cyclotron points at, in place of their checked-out HEADs.
        gitlinks = {path: snapshots[real]["commit"] for real, path in submodule_roots.items() if real in snapshots}
        state["cyclotron"] = record(root, "cyclotron", gitlinks)
        state["submodules"] = submodules
    dependencies = {}
    for name, dependency_root in _dependency_roots().items():
        real = os.path.realpath(dependency_root)
        if root is not None and real == os.path.realpath(root):
            continue
        dependencies[name] = (
            {"submodule": submodule_roots[real]} if real in submodule_roots else record(dependency_root, name)
        )
    state["dependencies"] = dependencies
    # Kept for readers of older records; ``dependencies`` has the full record.
    isaaclab = importlib.util.find_spec("isaaclab")
    isaaclab_root = _tracked_root(isaaclab.origin) if isaaclab and isaaclab.origin else None
    state["isaaclab_commit"] = _git(isaaclab_root, "rev-parse", "HEAD") if isaaclab_root else None
    state["packages"] = {name: _version(name) for name in PACKAGES}
    robot = robot_model_path(env)
    state["robot_model"] = _robot_model_record(robot) if robot else None
    actor = actor_code(agent) if agent else None
    if actor:
        state["actor_code"] = actor
    if policy_io:
        state["policy_io"] = policy_io
    if loaded_checkpoint:
        state["loaded_checkpoint"] = loaded_checkpoint
    return state


# -- Requiring committed code before training ---------------------------------------------------------------------


def training_repos(package: str | None = None) -> list[tuple[str, str]]:
    """The repositories that must be committed before training, as (label, root): cyclotron, then each checked-out
    submodule by its path. Empty when git doesn't track the cyclotron package."""
    root = _tracked_root(package or package_dir())
    if root is None:
        return []
    submodules = [(path, os.path.join(root, path)) for path, _, initialized in _submodules(root) if initialized]
    return [("cyclotron", root), *submodules]


def _changes(root: str) -> list[str]:
    """What isn't committed in ``root``, as ``git status --porcelain`` lines: changed files and new ones that aren't
    ignored (ignored files are private and never count), and submodules moved to another commit, not changes inside
    them (each submodule is checked on its own)."""
    result = _run_git(root, "status", "--porcelain", "--untracked-files=all", "--ignore-submodules=dirty")
    if result is None or result.returncode != 0:
        return [f"?? (git status failed: {result.stderr.strip() if result is not None else 'git could not be run'})"]
    return [line for line in result.stdout.splitlines() if line]


def _head(root: str) -> str:
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    return f"{branch if branch and branch != 'HEAD' else 'a detached HEAD'} @ {_short(_git(root, 'rev-parse', 'HEAD'))}"


def snapshot_branch_name(task: str | None, when: datetime | None = None) -> str:
    """The branch a snapshot is committed to: ``exp/<task>/<timestamp>``."""
    stamp = (when or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", task or "").strip(".-") or "run"
    return f"{SNAPSHOT_BRANCH_PREFIX}/{name}/{stamp}"


def _snapshot(root: str, branch: str, message: str, gitlinks: dict[str, str] | None = None) -> dict:
    """Commit ``root``'s working tree on top of HEAD to a new ``branch``, without moving HEAD or touching the index
    or the files. Returns the commit and the HEAD (commit and branch) it was made on."""
    head = _git_or_raise(root, "rev-parse", "HEAD")
    head_branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    tree, _ = _working_tree(root, gitlinks)
    if tree is None:
        raise RuntimeError(f"git couldn't read the working tree of {root}")
    commit = _git_or_raise(root, "commit-tree", tree, "-p", head, "-m", message)
    # An empty old value: the branch must not exist yet, so a snapshot never moves someone's branch.
    _git_or_raise(root, "update-ref", "-m", "cyclotron: training snapshot", f"refs/heads/{branch}", commit, "")
    return {"commit": commit, "of": {"commit": head, "branch": None if head_branch == "HEAD" else head_branch}}


def snapshot_working_trees(repos: list[tuple[str, str]], branch: str, message: str) -> dict:
    """Commit each of ``repos`` (``training_repos``) that has uncommitted changes to ``branch``: submodules first,
    then cyclotron, whose commit points at the submodules' snapshots. Returns ``{"branch", "commits"}``, the commits
    keyed by the repository's real path, which ``record_code_state`` takes as ``snapshot``."""
    commits, gitlinks = {}, {}
    for label, root in repos[1:]:
        if _changes(root):
            commits[os.path.realpath(root)] = _snapshot(root, branch, message)
            gitlinks[label] = commits[os.path.realpath(root)]["commit"]
    label, root = repos[0]
    if _changes(root) or gitlinks:
        commits[os.path.realpath(root)] = _snapshot(root, branch, message, gitlinks)
    return {"branch": branch, "commits": commits}


def _log_unpushed(repos: list[tuple[str, str]], log) -> None:
    unpushed = [
        f"{label} ({_head(root)})" for label, root in repos if _pushed(root, _git(root, "rev-parse", "HEAD")) is False
    ]
    if unpushed:
        log(
            f"[INFO] Not on any remote branch yet: {', '.join(unpushed)}. Training goes on; push it so the run's code"
            " can be checked out on another machine."
        )


def prepare_training_code(
    task: str | None,
    allow_dirty: bool = False,
    snapshot: bool = False,
    interactive: bool = False,
    ask=input,
    log=print,
    package: str | None = None,
) -> dict | None:
    """Require the code a run trains with to be committed, before Isaac Sim starts. Returns the snapshot it made, if
    any, for ``record_code_state``; raises ``SystemExit`` to stop training.

    Cyclotron and its checked-out submodules must have no uncommitted changes: changed files and new files that
    aren't ignored count, files in ``.gitignore`` are private and never do, and the commit needn't be pushed. With
    changes, training stops unless they are committed to a new branch ``exp/<task>/<timestamp>``: a snapshot made on
    top of the current commit that leaves the branch, staging area and files as they are. It is asked for when
    ``interactive`` (``ask`` gets the question), or given beforehand with ``snapshot``. ``allow_dirty`` trains with
    the changes uncommitted, saved as patches in the run. The Isaac Lab checkout and editable packages never stop
    training: their uncommitted changes are warned about and saved as patches.
    """
    repos = training_repos(package)
    if not repos:
        log("[WARNING] git doesn't track the cyclotron package, so this run's code can't be recorded by commit.")
        return None
    for name, root in _dependency_roots().items():
        if os.path.realpath(root) not in {os.path.realpath(r) for _, r in repos} and _changes(root):
            log(
                f"[WARNING] {name} is imported from {root}, which has uncommitted changes. Training goes on and saves"
                f" them in the run's {PATCH_DIR}/{name}.patch; commit them so the run's code is in commits alone."
            )
    pending = {label: (root, lines) for label, root in repos if (lines := _changes(root))}
    if not pending:
        _log_unpushed(repos, log)
        return None
    lines = ["[INFO] The code this run trains with has uncommitted changes:"]
    for label, (root, changes) in pending.items():
        lines.append(f"  {label} ({_head(root)}):")
        lines += [f"    {line}" for line in changes[:20]]
        if len(changes) > 20:
            lines.append(f"    ... and {len(changes) - 20} more")
    log("\n".join(lines))
    if allow_dirty:
        log(
            f"[WARNING] --allow-dirty: training with them uncommitted. The run saves them as patches in its {PATCH_DIR}/"
            " folder, so its commits alone won't give its code back."
        )
        return None
    large = [f"{label}: {path}" for label, (root, _) in pending.items() for path in _large_new_files(root)]
    if large:
        raise SystemExit(
            f"[ERROR] New files bigger than {LARGE_FILE_BYTES // 2**20} MB, which a snapshot won't commit:\n  "
            + "\n  ".join(large)
            + "\nAdd them to .gitignore if they are data, or commit them yourself; or train with --allow-dirty."
        )
    branch = snapshot_branch_name(task)
    if not snapshot:
        if not interactive:
            raise SystemExit(
                "[ERROR] Training needs its code committed. Commit the changes above, or rerun with --snapshot to"
                f" commit them to a new branch {branch} without changing your checkout, or with --allow-dirty to"
                " train with them uncommitted."
            )
        question = (
            f"Commit them to a new branch {branch}, on top of your current commit? Your branch, staging area and"
            " files stay as they are, and files in .gitignore are left out. [y/N] "
        )
        if ask(question).strip().lower() not in ("y", "yes"):
            raise SystemExit(
                "[ERROR] Stopped. Commit the changes above, or rerun with --allow-dirty to train with them uncommitted."
            )
    message = f"Snapshot of the working tree for a {task or 'training'} run, committed by cyclotron's train.py."
    try:
        taken = snapshot_working_trees(repos, branch, message)
    except RuntimeError as error:
        raise SystemExit(f"[ERROR] Couldn't commit the changes: {error}") from error
    labels = {os.path.realpath(root): label for label, root in repos}
    made = ", ".join(f"{labels[real]} {_short(commit['commit'])}" for real, commit in taken["commits"].items())
    log(
        f"[INFO] Committed to branch {branch}: {made}. Your checkout is unchanged. To share the code, push the branch"
        f" in each of these repositories: git push origin {branch}"
    )
    return taken


def write_code_state(params_dir: str, state: dict) -> None:
    """Write ``code_state.yaml`` into a run's ``params/`` folder."""
    os.makedirs(params_dir, exist_ok=True)
    with open(os.path.join(params_dir, CODE_STATE_FILE), "w") as f:
        yaml.safe_dump(state, f, sort_keys=False)


def hash_run_configs(params_dir: str) -> dict[str, str]:
    """The sha256 of the ``env.yaml`` and ``agent.yaml`` in ``params_dir``, which training records in
    ``code_state.yaml`` so that editing them afterwards shows."""
    paths = {name: os.path.join(params_dir, name) for name in RUN_CONFIGS}
    return {name: _sha256(path) for name, path in paths.items() if os.path.isfile(path)}


# -- Reading the record -------------------------------------------------------------------------------------------


def read_code_state(run_dir: str) -> dict | None:
    """The run's ``params/code_state.yaml``, or None when it has none."""
    path = os.path.join(run_dir, "params", CODE_STATE_FILE)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return yaml.safe_load(f) or {}


def code_state_missing(run_dir: str) -> bool:
    """Whether the run has no ``code_state.yaml``, which cyclotron's training always writes into ``params/``.

    Isaac Lab's own ``train.py`` doesn't, so this is true for a run from another codebase. It is also true for a
    cyclotron run trained before training recorded one, which can't be told apart.
    """
    return read_code_state(run_dir) is None


def edited_run_configs(run_dir: str) -> list[str] | None:
    """Which of the run's ``env.yaml`` and ``agent.yaml`` changed or went missing since training, by the sha256 its
    ``code_state.yaml`` recorded; None when the run didn't record them (trained before training did)."""
    recorded = (read_code_state(run_dir) or {}).get("run_configs")
    if not recorded:
        return None
    current = hash_run_configs(os.path.join(run_dir, "params"))
    return [name for name, digest in recorded.items() if current.get(name) != digest]


def _short(commit: str | None) -> str:
    return commit[:7] if commit else "unknown"


def _where(code: dict) -> str:
    if not code.get("commit"):
        # Not in git, or git failed: there is no branch to name, detached or not.
        return "code git doesn't track"
    place = f"{code.get('branch') or 'a detached HEAD'} @ {_short(code.get('commit'))}"
    if code.get("dirty") is None:
        return place + " (uncommitted changes unknown)"
    if not code["dirty"]:
        return place
    patch = (code.get("patch") or {}).get("file")
    # A run's patch can be applied on a checkout of the commit to give its code back.
    return place + (f" with uncommitted changes, saved in the run's {patch}" if patch else " with uncommitted changes")


def _rsl_rl_commits(run_dir: str) -> list[dict]:
    """For runs trained before ``code_state.yaml`` existed: the commits rsl_rl logged in the run's ``git/*.diff``,
    one per repository, with its branch and whether it had uncommitted changes."""
    records = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "git", "*.diff"))):
        with open(path) as f:
            text = f.read()
        commit = re.search(r"--- git commit ---\s+([0-9a-f]{7,40})", text)
        branch = re.search(r"^On branch (\S+)", text, re.MULTILINE)
        diff = text.split("--- git diff ---", 1)[1] if "--- git diff ---" in text else ""
        if commit:
            record = {"commit": commit.group(1), "branch": branch and branch.group(1), "dirty": bool(diff.strip())}
            records.setdefault(commit.group(1), {**record, "file": os.path.basename(path)})
    return list(records.values())


def training_code(run_dir: str) -> str | None:
    """Where the code a run was trained with is, e.g. ``exp/drift @ 32aef5c``, or None if the run doesn't say.

    Runs trained before ``code_state.yaml`` existed can name several commits: rsl_rl logged one per repository.
    """
    state = read_code_state(run_dir)
    if state is not None:
        code = state.get("cyclotron") or {}
        return _where(code) if code.get("commit") else None
    return " or ".join(f"{_where(record)} (git/{record['file']})" for record in _rsl_rl_commits(run_dir)) or None


def training_commit(run_dir: str) -> str | None:
    """The commit a run was trained with, or None when the run doesn't record one (or names several). A run trained
    with uncommitted changes, or without knowing whether it had any, gets ``-dirty`` appended, as ``git describe
    --dirty`` does: the commit alone isn't known to be its code."""
    state = read_code_state(run_dir)
    if state is not None:
        code = state.get("cyclotron") or {}
        records = [code] if code.get("commit") else []
    else:
        records = _rsl_rl_commits(run_dir)
    if len(records) != 1:
        return None
    return records[0]["commit"] + ("" if records[0].get("dirty") is False else "-dirty")


def training_robot_model(run_dir: str) -> dict | None:
    """The robot model a run was trained with, as ``code_state.yaml`` recorded it (name, repo, urdf_filepath, sha256,
    commit, dirty); None when the run doesn't record one."""
    return (read_code_state(run_dir) or {}).get("robot_model") or None


def _recorded_repos(state: dict) -> list[tuple[str, dict]]:
    """Each repository a run's ``code_state.yaml`` records with a commit, as (label, record): cyclotron, its
    checked-out submodules, and dependencies that aren't a cyclotron submodule."""
    repos = [("cyclotron", state.get("cyclotron") or {})]
    repos += [(path, record or {}) for path, record in (state.get("submodules") or {}).items()]
    repos += [(name, record or {}) for name, record in (state.get("dependencies") or {}).items()]
    return [
        (label, record)
        for label, record in repos
        if record.get("commit") and "submodule" not in record and record.get("initialized") is not False
    ]


def _local_root(label: str) -> str | None:
    """The checkout here that a recorded repository's label names: cyclotron, a cyclotron submodule by its path, or
    the checkout a dependency is imported from. None when there is none."""
    cyclotron = _tracked_root(package_dir())
    if label == "cyclotron":
        return cyclotron
    if cyclotron and os.path.isdir(os.path.join(cyclotron, label)):
        # An uninitialized submodule's folder belongs to cyclotron's own checkout.
        submodule = _git(os.path.join(cyclotron, label), "rev-parse", "--show-toplevel")
        same = submodule and os.path.realpath(submodule) == os.path.realpath(os.path.join(cyclotron, label))
        return submodule if same else None
    return _dependency_roots().get(label)


def training_code_status(run_dir: str) -> dict[str, list[str]]:
    """Which of a run's repositories were trained with uncommitted changes (``uncommitted``), and which of its commits
    are on no remote branch (``unpushed``), as ``label (branch @ commit)`` entries.

    Uncommitted counts a repository whose record says dirty, or can't say (dirty unknown). Pushed is checked again in
    this machine's checkouts when they have the commit, so a commit pushed since training no longer counts; otherwise
    the record's ``pushed`` is used, and a record from before training checked it counts as neither. A run without
    ``code_state.yaml`` falls back to the commits rsl_rl logged in its ``git/*.diff``.
    """
    state = read_code_state(run_dir)
    if state is None:
        records = [(record["file"], record) for record in _rsl_rl_commits(run_dir)]
        return {"uncommitted": [f"{label} ({_where(r)})" for label, r in records if r["dirty"]], "unpushed": []}
    uncommitted, unpushed = [], []
    for label, record in _recorded_repos(state):
        place = f"{label} ({record.get('branch') or 'a detached HEAD'} @ {_short(record['commit'])})"
        if record.get("dirty") is not False:
            uncommitted.append(place)
        root = _local_root(label)
        known_here = root is not None and _git(root, "cat-file", "-e", f"{record['commit']}^{{commit}}") is not None
        pushed = _pushed(root, record["commit"]) if known_here else None
        if (pushed if pushed is not None else record.get("pushed")) is False:
            unpushed.append(place)
    return {"uncommitted": uncommitted, "unpushed": unpushed}


def check_out_hint(run_dir: str) -> str:
    trained = training_code(run_dir)
    if not trained:
        return "Train a new run, or check out the code the run was trained with (the run doesn't record its commit)."
    return f"Check out the code the run was trained with ({trained}), or train a new run."


def current_code() -> str:
    """Where the cyclotron package is imported from, e.g. ``exp/drift @ 32aef5c with uncommitted changes``."""
    return _where(_git_state(package_dir()))


# -- Checking the current code against the record -----------------------------------------------------------------

ACTOR_CODE_UNCHANGED, ACTOR_CODE_CHANGED, ACTOR_CODE_UNRECORDED = "unchanged", "changed", "unrecorded"
ROBOT_MODEL_MATCHED, ROBOT_MODEL_CHANGED, ROBOT_MODEL_UNCHECKED = "matched", "changed", "unchecked"


def actor_code_differences(run_dir: str, agent: dict) -> tuple[str, list[str]]:
    """Compare the code of the network a run deploys with what its ``code_state.yaml`` recorded (``actor_code``).

    ``agent`` is the run's saved agent config. Returns ``(status, lines)``: ``"unchanged"``, ``"changed"`` with one
    line per module that differs, or ``"unrecorded"`` when the run didn't record it (trained before training did, or
    outside cyclotron), which can't be checked.
    """
    recorded = (read_code_state(run_dir) or {}).get("actor_code")
    if not recorded:
        return ACTOR_CODE_UNRECORDED, []
    current = actor_code(agent)
    if current is None:
        return ACTOR_CODE_CHANGED, [
            f"the network class {actor_class_name(agent)} can't be imported by the current code"
        ]
    lines = [f"{name}: changed" for name in recorded if name in current and recorded[name] != current[name]]
    lines += [f"{name}: added" for name in current if name not in recorded]
    lines += [f"{name}: removed" for name in recorded if name not in current]
    return (ACTOR_CODE_CHANGED, lines) if lines else (ACTOR_CODE_UNCHANGED, [])


def robot_model_check(run_dir: str, env: dict) -> tuple[str, str | None]:
    """Compare the robot model the current config loads with the one the run was trained with, by sha256.

    ``env`` is the current env config as a dict. Returns ``(status, line)``: ``"matched"``, ``"changed"`` with a line
    naming both, or ``"unchecked"`` when the run recorded no robot model or the current one isn't a local file.
    """
    trained = training_robot_model(run_dir) or {}
    path = robot_model_path(env)
    if not trained.get("sha256") or path is None:
        return ROBOT_MODEL_UNCHECKED, None
    if same_robot_model(path, trained):
        return ROBOT_MODEL_MATCHED, None
    now = _robot_model_record(path)
    return ROBOT_MODEL_CHANGED, f"{_model_where(trained)} -> {_model_where(now)}"


def same_robot_model(urdf: str, trained: dict) -> bool:
    """Whether the robot model ``urdf`` belongs to is the one a run recorded (``trained``): the same urdf, and the same
    ``motors.yaml`` when the run recorded one (runs from before motors.yaml record none)."""
    if not os.path.isfile(urdf) or _sha256(urdf) != trained.get("sha256"):
        return False
    if trained.get("motors_sha256") is None:
        return True
    motors = motors_path(urdf)
    return os.path.isfile(motors) and _sha256(motors) == trained["motors_sha256"]


def _model_where(record: dict) -> str:
    # The sha256 tells the two apart when the same commit has uncommitted edits to the URDF.
    place = f"{record.get('urdf_filepath') or 'unknown'} @ {_short(record.get('commit'))}"
    if record.get("commit") and record.get("dirty") is not False:
        place += " with uncommitted changes" if record.get("dirty") else " (uncommitted changes unknown)"
    motors = f", motors.yaml {record['motors_sha256'][:12]}" if record.get("motors_sha256") else ""
    return f"{place} (sha256 {record['sha256'][:12]}{motors})"


def describe_changes(
    run_dir: str,
    env_cfg: dict,
    agent_cfg: dict,
    consequence: str,
    policy_io: dict | None = None,
    robot_model_note: str | None = None,
) -> tuple[str, str]:
    """Compare a run with the current code. Returns the message to print and its level: ``"ok"``, ``"warning"``,
    or ``"error"`` when the policy's network changed in a way its weights can't show.

    ``env_cfg`` and ``agent_cfg`` are the current configs as plain dicts (Isaac Lab's ``class_to_dict``), taken where
    training saves them: after the environment is created. ``policy_io`` is what the live environment resolves the
    policy's inputs and outputs to (``policy_io.resolve_policy_io``), compared with what training recorded.
    ``robot_model_note`` follows a changed robot model: why the run's own wasn't loaded (``load_training_robot_model``).
    """
    params = os.path.join(run_dir, "params")
    if not all(os.path.isfile(os.path.join(params, name)) for name in RUN_CONFIGS):
        return (
            f"[WARNING] {params} has no env.yaml and agent.yaml, so changes since training can't be checked.",
            "warning",
        )
    saved = load_run_configs(run_dir)
    current = normalize_config(env_cfg), normalize_config(agent_cfg)
    errors, settings = interface_differences(policy_interface(*saved), policy_interface(*current))
    recorded_io = (read_code_state(run_dir) or {}).get("policy_io")
    resolved = policy_io_differences(recorded_io, policy_io) if recorded_io and policy_io else []
    _, robot = robot_model_check(run_dir, current[0])
    _, network = actor_code_differences(run_dir, saved[1])
    if not (errors or settings or resolved or robot or network):
        return "[INFO] Checked the run against the current code: nothing changed since training.", "ok"
    if errors:
        lines = ["[ERROR] The policy's network changed since this run was trained; its weights would compute something"]
        lines += ["  else in the network the current code builds."] + [f"    {line}" for line in errors]
    else:
        lines = ["[WARNING] The code has changed since this run was trained."]
    sections = [
        ("Policy settings (what the policy sees and does)", settings),
        ("Joints and gains the policy's inputs and outputs resolve to", resolved),
        ("Robot model", [robot, *([robot_model_note] if robot_model_note else [])] if robot else []),
        ("Code of the policy's network", network),
    ]
    for title, changes in sections:
        if changes:
            lines += [f"  {title}:"] + [f"    {line}" for line in changes]
    lines.append(f"  {check_out_hint(run_dir) if errors else consequence}")
    return "\n".join(lines), "error" if errors else "warning"
