from __future__ import annotations

import hashlib
import os
import shutil
import subprocess

import pytest
import yaml
from config_samples import dump, make_agent, make_env

from cyclotron.code_state import (
    CODE_STATE_FILE,
    _git_state,
    _model_where,
    _where,
    _without_credentials,
    actor_code,
    actor_code_differences,
    check_out_hint,
    code_state_missing,
    describe_changes,
    edited_run_configs,
    hash_run_configs,
    prepare_training_code,
    read_code_state,
    record_code_state,
    robot_model_check,
    same_robot_model,
    training_code,
    training_code_status,
    training_commit,
    training_robot_model,
    write_code_state,
)

TRAINED_ON = {"commit": "32aef5c5ec11641f785bfd3c4aebb9c4de6bdc6b", "branch": "exp/drift", "dirty": False}

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def make_repo(path):
    """A git repository at ``path`` with a test identity; returns a ``git(*args)`` that runs in it."""
    path.mkdir(parents=True, exist_ok=True)

    def git(*args):
        return subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True, text=True).stdout

    git("init", "-q", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    git("config", "commit.gpgsign", "false")
    return git


def with_robot(env: dict, urdf) -> dict:
    env["scene"]["robot"]["spawn"] = {"asset_path": str(urdf)}
    return env


def test_code_state_records_git_versions_and_the_robot_model_but_no_files(tmp_path):
    urdf = tmp_path / "asimov_1.urdf"
    urdf.write_text("<robot/>")
    io = {"actions": {"joint_names": ["hip"], "scale": [0.25]}, "observations": {}}
    state = record_code_state(
        with_robot(make_env(), urdf), "2026-09-26_base/model_500.pt", agent=make_agent(), policy_io=io
    )
    assert list(state) == [
        "cyclotron",
        "submodules",
        "dependencies",
        "isaaclab_commit",
        "packages",
        "robot_model",
        "actor_code",
        "policy_io",
        "loaded_checkpoint",
    ]
    # Git's view of the package, not a hash of each of its files.
    assert set(state["cyclotron"]) == {"commit", "branch", "remote", "dirty", "pushed"}
    assert state["policy_io"] == io
    write_code_state(str(tmp_path / "params"), state)
    text = (tmp_path / "params" / CODE_STATE_FILE).read_text()
    assert state["robot_model"]["urdf_filepath"] == "asimov_1.urdf" and str(tmp_path) not in text
    assert yaml.safe_load(text)["loaded_checkpoint"] == "2026-09-26_base/model_500.pt"
    # Without an agent or a resolved environment there is nothing to record for them.
    assert not {"actor_code", "policy_io", "loaded_checkpoint"} & set(record_code_state(make_env()))


def test_read_code_state_is_none_without_the_file(tmp_path):
    assert read_code_state(str(tmp_path)) is None
    assert code_state_missing(str(tmp_path))
    (tmp_path / "params").mkdir()
    (tmp_path / "params" / CODE_STATE_FILE).write_text("")
    assert read_code_state(str(tmp_path)) == {}
    assert not code_state_missing(str(tmp_path))


def test_actor_code_hashes_the_network_modules_and_not_the_rest_of_the_library():
    modules = actor_code(make_agent())
    assert {"rsl_rl.models.mlp_model", "rsl_rl.modules.mlp", "rsl_rl.modules.normalization"} <= set(modules)
    assert all(name.startswith(("rsl_rl.models", "rsl_rl.modules")) for name in modules)
    # Every network module, whichever the run uses; the distilled student is found under its own key.
    assert "rsl_rl.modules.rnn" in modules
    student = {"class_name": "DistillationRunner", "student": {"class_name": "MLPModel"}}
    assert actor_code(student) == modules
    assert actor_code({"actor": {}}) is None and actor_code({"actor": {"class_name": "NoSuchModel"}}) is None


def test_actor_code_adds_the_module_of_a_custom_network(tmp_path, monkeypatch):
    source = "from rsl_rl.models import MLPModel\n\n\nclass WideModel(MLPModel):\n    pass\n"
    (tmp_path / "wide_model.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    modules = actor_code({"actor": {"class_name": "wide_model:WideModel"}})
    assert modules["wide_model"] == hashlib.sha256(source.encode()).hexdigest()
    assert set(modules) - {"wide_model"} == set(actor_code(make_agent()))


def test_actor_code_differences_compare_with_what_the_run_recorded(tmp_path, monkeypatch):
    agent = make_agent()
    # Runs that recorded no network code, or no code_state.yaml at all, can't be checked.
    assert actor_code_differences(str(tmp_path), agent) == ("unrecorded", [])
    write_code_state(str(tmp_path / "params"), record_code_state(make_env()))
    assert actor_code_differences(str(tmp_path), agent) == ("unrecorded", [])

    write_code_state(str(tmp_path / "params"), record_code_state(make_env(), agent=agent))
    assert actor_code_differences(str(tmp_path), agent) == ("unchanged", [])

    recorded = actor_code(agent)
    monkeypatch.setattr(
        "cyclotron.code_state.actor_code",
        lambda _: {**recorded, "rsl_rl.modules.mlp": "0" * 64, "rsl_rl.modules.extra": "1" * 64},
    )
    status, lines = actor_code_differences(str(tmp_path), agent)
    assert status == "changed"
    assert lines == ["rsl_rl.modules.mlp: changed", "rsl_rl.modules.extra: added"]
    monkeypatch.setattr("cyclotron.code_state.actor_code", lambda _: None)
    assert actor_code_differences(str(tmp_path), agent)[0] == "changed"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_robot_model_records_its_path_commit_and_whether_the_model_repository_is_dirty(tmp_path):
    def git(*args):
        return subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    git("config", "commit.gpgsign", "false")
    (tmp_path / "sim-model" / "urdf").mkdir(parents=True)
    (tmp_path / "sim-model" / "assets").mkdir()
    urdf = tmp_path / "sim-model" / "urdf" / "asimov_1.urdf"
    urdf.write_text('<robot name="asimov_1"/>')
    (tmp_path / "sim-model" / "assets" / "leg.STL").write_text("mesh")
    git("add", ".")
    git("commit", "-q", "-m", "model")
    git("remote", "add", "origin", "https://user:token@github.com/menloresearch/asimov-1.git")
    env = {"scene": {"robot": {"spawn": {"asset_path": str(urdf)}}}}

    robot = record_code_state(env)["robot_model"]
    assert set(robot) == {
        "name", "repo", "urdf_filepath", "sha256", "motors_sha256", "commit", "dirty", "urdf_tracked"
    }  # fmt: skip
    assert robot["motors_sha256"] is None
    assert robot["urdf_tracked"] is True
    assert robot["name"] == "asimov_1"
    # The path from the repository's root, and the repository it belongs to, without credentials.
    assert robot["urdf_filepath"] == "sim-model/urdf/asimov_1.urdf" and robot["repo"] == "menloresearch/asimov-1"
    git("remote", "set-url", "origin", "git@github.com:menloresearch/asimov-1.git")
    assert record_code_state(env)["robot_model"]["repo"] == "menloresearch/asimov-1"
    assert robot["commit"] == git("rev-parse", "HEAD").strip() and robot["dirty"] is False

    # A mesh next to the urdf changed: the commit alone isn't the model.
    (tmp_path / "sim-model" / "assets" / "leg.STL").write_text("edited")
    assert record_code_state(env)["robot_model"]["dirty"] is True

    # The model's motors.yaml is recorded by its sha256.
    (tmp_path / "sim-model" / "motors.yaml").write_text("motors: {}")
    assert record_code_state(env)["robot_model"]["motors_sha256"] == hashlib.sha256(b"motors: {}").hexdigest()

    # A urdf built from a tracked one and never added: the repository's commit, its path there, and dirty.
    built = tmp_path / "sim-model" / "urdf" / "asimov_1_25dof.urdf"
    built.write_text('<robot name="asimov_1"/>')
    robot = record_code_state({"scene": {"robot": {"spawn": {"asset_path": str(built)}}}})["robot_model"]
    assert robot["urdf_filepath"] == "sim-model/urdf/asimov_1_25dof.urdf" and robot["repo"] == "menloresearch/asimov-1"
    assert robot["commit"] == git("rev-parse", "HEAD").strip() and robot["dirty"] is True


def test_robot_model_outside_git_has_only_its_file_name_and_hash(tmp_path):
    urdf = tmp_path / "asimov_1.urdf"
    urdf.write_text("<robot/>")
    env = {"scene": {"robot": {"spawn": {"asset_path": str(urdf)}}}}
    robot = record_code_state(env)["robot_model"]
    assert robot["urdf_filepath"] == "asimov_1.urdf" and robot["sha256"]
    assert robot["repo"] is None and robot["commit"] is None and robot["dirty"] is None
    assert robot["urdf_tracked"] is False
    # <robot/> has no name; a file that isn't xml has none either.
    assert robot["name"] is None
    urdf.write_text("not xml")
    assert record_code_state(env)["robot_model"]["name"] is None


def test_training_robot_model_reads_the_run_record(tmp_path):
    assert training_robot_model(str(tmp_path)) is None
    robot = {"name": "asimov_1", "repo": "o/r", "urdf_filepath": "urdf/asimov_1.urdf"}
    robot.update(sha256="abc", commit="123", dirty=False)
    write_code_state(str(tmp_path / "params"), {"robot_model": robot})
    assert training_robot_model(str(tmp_path)) == robot
    write_code_state(str(tmp_path / "params"), {"robot_model": None})
    assert training_robot_model(str(tmp_path)) is None


def test_robot_model_check_compares_the_urdf_the_current_config_loads(tmp_path):
    urdf = tmp_path / "asimov_1.urdf"
    urdf.write_text('<robot name="asimov_1"/>')
    env = with_robot(make_env(), urdf)
    run = str(tmp_path / "run")
    # Nothing recorded, or no local robot model now: there is nothing to compare.
    assert robot_model_check(run, env) == ("unchecked", None)
    write_code_state(os.path.join(run, "params"), record_code_state(env))
    assert robot_model_check(run, make_env()) == ("unchecked", None)

    assert robot_model_check(run, env) == ("matched", None)
    before = hashlib.sha256(urdf.read_bytes()).hexdigest()[:12]
    urdf.write_text('<robot name="asimov_1"><link name="base"/></robot>')
    after = hashlib.sha256(urdf.read_bytes()).hexdigest()[:12]
    line = f"asimov_1.urdf @ unknown (sha256 {before}) -> asimov_1.urdf @ unknown (sha256 {after})"
    assert robot_model_check(run, env) == ("changed", line)


def test_robot_model_check_compares_motors_yaml_too(tmp_path):
    (tmp_path / "model" / "urdf").mkdir(parents=True)
    urdf = tmp_path / "model" / "urdf" / "asimov_1.urdf"
    urdf.write_text('<robot name="asimov_1"/>')
    motors = tmp_path / "model" / "motors.yaml"
    motors.write_text("motors: {A: {armature: 0.1}}")
    env = with_robot(make_env(), urdf)
    run = str(tmp_path / "run")
    write_code_state(os.path.join(run, "params"), record_code_state(env))
    assert robot_model_check(run, env) == ("matched", None)
    # The same urdf with other motor specs is another robot model.
    before = hashlib.sha256(motors.read_bytes()).hexdigest()[:12]
    motors.write_text("motors: {A: {armature: 0.2}}")
    after = hashlib.sha256(motors.read_bytes()).hexdigest()[:12]
    status, line = robot_model_check(run, env)
    assert status == "changed" and f"motors.yaml {before}" in line and f"motors.yaml {after}" in line
    assert not same_robot_model(str(urdf), training_robot_model(run))
    # A run recorded before motors.yaml existed is compared by its urdf only.
    assert same_robot_model(str(urdf), {**training_robot_model(run), "motors_sha256": None})


def test_describe_changes_says_why_the_run_s_robot_model_wasnt_loaded(tmp_path):
    params = tmp_path / "params"
    params.mkdir()
    (params / "env.yaml").write_text(dump(make_env()))
    (params / "agent.yaml").write_text(dump(make_agent()))
    urdf = tmp_path / "asimov_1.urdf"
    urdf.write_text('<robot name="asimov_1"/>')
    trained = {"urdf_filepath": "sim-model/urdf/asimov_1.urdf", "sha256": "bcd9a911c193de", "commit": "732cc60dcb8f"}
    write_code_state(str(params), {"robot_model": {**trained, "dirty": False}})
    now = hashlib.sha256(urdf.read_bytes()).hexdigest()[:12]
    message, level = describe_changes(
        str(tmp_path), with_robot(make_env(), urdf), make_agent(), "Behaviour may differ.", None, "Fetching failed."
    )
    assert level == "warning" and message.splitlines()[1:4] == [
        "  Robot model:",
        f"    sim-model/urdf/asimov_1.urdf @ 732cc60 (sha256 bcd9a911c193) -> asimov_1.urdf @ unknown (sha256 {now})",
        "    Fetching failed.",
    ]
    # Only under a changed robot model.
    write_code_state(str(params), {"robot_model": record_code_state(with_robot(make_env(), urdf))["robot_model"]})
    message, _ = describe_changes(
        str(tmp_path), with_robot(make_env(), urdf), make_agent(), "Behaviour may differ.", None, "Fetching failed."
    )
    assert "Fetching failed." not in message


def test_a_robot_model_edited_at_the_same_commit_names_the_uncommitted_changes():
    record = {"urdf_filepath": "urdf/asimov_1.urdf", "commit": "732cc60dcb8f", "sha256": "bcd9a911c193de"}
    assert _model_where({**record, "dirty": False}) == "urdf/asimov_1.urdf @ 732cc60 (sha256 bcd9a911c193)"
    assert _model_where({**record, "dirty": True}) == (
        "urdf/asimov_1.urdf @ 732cc60 with uncommitted changes (sha256 bcd9a911c193)"
    )
    assert "(uncommitted changes unknown)" in _model_where({**record, "dirty": None})


def test_remote_credentials_are_not_recorded():
    assert _without_credentials("https://user:token@github.com/org/repo.git") == "https://github.com/org/repo.git"
    assert _without_credentials("git@github.com:org/repo.git") == "git@github.com:org/repo.git"
    # No part of a password with an @ in it is left behind.
    assert _without_credentials("https://user:p@ss@host.com/org/repo.git") == "https://host.com/org/repo.git"
    assert _without_credentials("https://token@github.com/org/repo.git") == "https://github.com/org/repo.git"
    # An @ after the host belongs to the path, not to the credentials.
    assert _without_credentials("https://host.com/org/repo@v1.git") == "https://host.com/org/repo@v1.git"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_dirty_covers_the_whole_repository_but_not_ignored_files(tmp_path):
    git = make_repo(tmp_path)
    package = tmp_path / "source" / "pkg"
    package.mkdir(parents=True)
    (package / "obs.py").write_text("scale = 0.25\n")
    (tmp_path / ".gitignore").write_text("private/\n")
    git("add", ".")
    git("commit", "-q", "-m", "trained here")
    assert _git_state(str(package))["dirty"] is False
    # Private files the repository ignores never count.
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "notes.md").write_text("mine\n")
    assert _git_state(str(package))["dirty"] is False
    # A changed launch script outside the package changes the run as much as a module in it.
    (tmp_path / "train.sh").write_text("python train.py\n")
    assert _git_state(str(package))["dirty"] is True


def test_edited_run_configs_compares_with_the_sha256_training_recorded(tmp_path):
    params = tmp_path / "params"
    params.mkdir()
    (params / "env.yaml").write_text(dump(make_env()))
    (params / "agent.yaml").write_text(dump(make_agent()))
    assert edited_run_configs(str(tmp_path)) is None  # no code_state.yaml
    write_code_state(str(params), record_code_state(make_env()))
    assert edited_run_configs(str(tmp_path)) is None  # trained before training recorded the hashes

    state = record_code_state(make_env())
    state["run_configs"] = hash_run_configs(str(params))
    write_code_state(str(params), state)
    assert edited_run_configs(str(tmp_path)) == []
    (params / "env.yaml").write_text(dump(make_env()).replace("decimation: 4", "decimation: 8"))
    os.remove(params / "agent.yaml")
    assert edited_run_configs(str(tmp_path)) == ["env.yaml", "agent.yaml"]


def test_describe_changes_is_quiet_when_nothing_changed_and_warns_otherwise(tmp_path):
    params = tmp_path / "params"
    params.mkdir()
    (params / "env.yaml").write_text(dump(make_env()))
    (params / "agent.yaml").write_text(dump(make_agent()))
    io = {"actions": {"joint_names": ["left_hip", "right_hip"], "scale": [0.25, 0.25]}, "observations": {}}
    write_code_state(str(params), {"cyclotron": TRAINED_ON, "policy_io": io})
    assert describe_changes(str(tmp_path), make_env(), make_agent(), "Behaviour may differ.", io) == (
        "[INFO] Checked the run against the current code: nothing changed since training.",
        "ok",
    )

    # The robot model resolves the actions to other joints.
    swapped = {**io, "actions": {"joint_names": ["right_hip", "left_hip"], "scale": [0.25, 0.25]}}
    message, level = describe_changes(str(tmp_path), make_env(), make_agent(), "Behaviour may differ.", swapped)
    assert level == "warning"
    assert message.splitlines() == [
        "[WARNING] The code has changed since this run was trained.",
        "  Joints and gains the policy's inputs and outputs resolve to:",
        "    action joint 0: left_hip -> right_hip",
        "    action joint 1: right_hip -> left_hip",
        "  Behaviour may differ.",
    ]

    env, agent = make_env(), make_agent()
    env["actions"]["joint_pos"]["scale"] = 0.5
    message, level = describe_changes(str(tmp_path), env, agent, "Behaviour may differ.")
    assert level == "warning"
    assert message.splitlines() == [
        "[WARNING] The code has changed since this run was trained.",
        "  Policy settings (what the policy sees and does):",
        "    env.actions.joint_pos.scale: 0.25 -> 0.5",
        "  Behaviour may differ.",
    ]
    agent["actor"]["activation"] = "relu"
    message, level = describe_changes(str(tmp_path), env, agent, "Behaviour may differ.")
    assert level == "error" and "agent.actor.activation: elu -> relu" in message and "Behaviour" not in message
    # The error names the commit to check out, from the run's code_state.yaml.
    assert message.splitlines()[-1] == (
        "  Check out the code the run was trained with (exp/drift @ 32aef5c), or train a new run."
    )

    os.remove(params / "env.yaml")
    message, level = describe_changes(str(tmp_path), env, agent, "Behaviour may differ.")
    assert level == "warning" and "can't be checked" in message


def write_git_record(run_dir, name: str, commit: str, branch: str, diff: str = "") -> None:
    git = run_dir / "git"
    git.mkdir(parents=True, exist_ok=True)
    (git / name).write_text(
        f"--- git commit ---\n{commit}\n\n\n--- git status ---\nOn branch {branch}\n\n\n--- git diff ---\n{diff}"
    )


def test_where_says_when_uncommitted_changes_are_unknown():
    assert _where(TRAINED_ON) == "exp/drift @ 32aef5c"
    assert _where({**TRAINED_ON, "dirty": True}) == "exp/drift @ 32aef5c with uncommitted changes"
    assert _where({**TRAINED_ON, "dirty": None}) == "exp/drift @ 32aef5c (uncommitted changes unknown)"
    assert _where({**TRAINED_ON, "branch": None}) == "a detached HEAD @ 32aef5c"
    assert _where({"commit": None}) == "code git doesn't track"


def test_training_code_names_the_commit_to_check_out(tmp_path):
    new_run, old_run, unknown = tmp_path / "new", tmp_path / "old", tmp_path / "unknown"
    write_code_state(
        str(new_run / "params"), {"cyclotron": {"commit": "32aef5c5ec11", "branch": "exp/drift", "dirty": True}}
    )
    assert training_code(str(new_run)) == "exp/drift @ 32aef5c with uncommitted changes"
    # Runs from before code_state.yaml: every commit rsl_rl logged, since either could be the training code.
    write_git_record(old_run, "drift.diff", "32aef5c5ec11641f785bfd3c4aebb9c4de6bdc6b", "exp/drift")
    write_git_record(old_run, "isaac_asimov.diff", "bdf28f5e8b60584fd6b8b50b7433d639c5d8b958", "main", "+w = 1\n")
    assert training_code(str(old_run)) == (
        "exp/drift @ 32aef5c (git/drift.diff) or main @ bdf28f5 with uncommitted changes (git/isaac_asimov.diff)"
    )
    assert check_out_hint(str(old_run)).startswith("Check out the code the run was trained with (exp/drift @")
    unknown.mkdir()
    assert training_code(str(unknown)) is None
    assert check_out_hint(str(unknown)) == (
        "Train a new run, or check out the code the run was trained with (the run doesn't record its commit)."
    )


def test_training_commit_returns_a_single_raw_commit_or_none(tmp_path):
    new_run, old_run, ambiguous = tmp_path / "new", tmp_path / "old", tmp_path / "ambiguous"
    write_code_state(str(new_run / "params"), {"cyclotron": {"commit": "32aef5c5ec11", "dirty": False}})
    assert training_commit(str(new_run)) == "32aef5c5ec11"
    write_code_state(str(new_run / "params"), {"cyclotron": {"commit": "32aef5c5ec11", "dirty": True}})
    assert training_commit(str(new_run)) == "32aef5c5ec11-dirty"
    # Unknown isn't clean: the commit alone isn't known to be the code.
    write_code_state(str(new_run / "params"), {"cyclotron": {"commit": "32aef5c5ec11", "dirty": None}})
    assert training_commit(str(new_run)) == "32aef5c5ec11-dirty"
    write_git_record(old_run, "isaac_asimov.diff", "bdf28f5e8b60584fd6b8b50b7433d639c5d8b958", "main")
    assert training_commit(str(old_run)) == "bdf28f5e8b60584fd6b8b50b7433d639c5d8b958"
    # Two logged repositories: either could be the training code, so no single commit is named.
    write_git_record(ambiguous, "a.diff", "32aef5c5ec11641f785bfd3c4aebb9c4de6bdc6b", "exp/drift")
    write_git_record(ambiguous, "b.diff", "bdf28f5e8b60584fd6b8b50b7433d639c5d8b958", "main")
    assert training_commit(str(ambiguous)) is None


def cyclotron_with_submodule(tmp_path):
    """A cyclotron-like repository: a package, an ignored logs/ folder and an asimov-1 submodule, all committed.
    Returns git runners for it and for the submodule, and the package folder."""
    model = make_repo(tmp_path / "asimov-1-origin")
    (tmp_path / "asimov-1-origin" / "model.urdf").write_text('<robot name="asimov_1"/>')
    model("add", ".")
    model("commit", "-q", "-m", "model")
    root = tmp_path / "cyclotron"
    git = make_repo(root)
    package = root / "source" / "pkg"
    package.mkdir(parents=True)
    (package / "task.py").write_text("reward = 1.0\n")
    (root / ".gitignore").write_text("logs/\n")
    git("add", ".")
    origin = str(tmp_path / "asimov-1-origin")
    git("-c", "protocol.file.allow=always", "submodule", "add", "-q", origin, "third_party/asimov-1")
    git("commit", "-q", "-m", "base")
    submodule = make_repo(root / "third_party" / "asimov-1")  # sets the identity in the cloned submodule
    return git, submodule, package


@needs_git
def test_uncommitted_changes_are_saved_as_a_patch_that_rebuilds_the_code(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    git = make_repo(root)
    package = root / "pkg"
    package.mkdir()
    (package / "task.py").write_text("reward = 1.0\n")
    (root / ".gitignore").write_text("private/\n")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD").strip()
    (package / "task.py").write_text("reward = 2.0\n")
    (package / "new_term.py").write_text("weight = 0.5\n")
    (package / "clip.bin").write_bytes(bytes(range(256)))
    (root / "private").mkdir()
    (root / "private" / "notes.txt").write_text("not for the run\n")
    monkeypatch.setattr("cyclotron.code_state.LARGE_FILE_BYTES", 1000)
    (package / "dataset.npz").write_bytes(b"x" * 2000)

    run = tmp_path / "run"
    code = record_code_state(package=str(package), patch_dir=str(run / "git"))["cyclotron"]
    patch = run / "git" / "cyclotron.patch"
    assert code["commit"] == base and code["dirty"] is True and code["pushed"] is False
    assert code["patch"] == {"file": "git/cyclotron.patch", "sha256": hashlib.sha256(patch.read_bytes()).hexdigest()}
    # Too large to be code: left out, and counted so the record says the patch isn't the whole difference.
    assert code["patch_left_out"] == 1
    assert b"dataset.npz" not in patch.read_bytes() and b"not for the run" not in patch.read_bytes()
    # The repository's own staging area is untouched: the new files are still untracked.
    assert git("diff", "--cached", "--name-only") == ""
    assert "?? pkg/new_term.py" in git("status", "--porcelain")

    # The commit plus the patch is the code the run trained with, new and binary files included.
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(root), str(clone)], check=True)
    subprocess.run(["git", "-C", str(clone), "apply", str(patch)], check=True)
    for name in ("task.py", "new_term.py", "clip.bin"):
        assert (clone / "pkg" / name).read_bytes() == (package / name).read_bytes()
    assert not (clone / "private").exists()
    # The record names the patch wherever it names the code.
    write_code_state(str(run / "params"), {"cyclotron": {**code, "branch": "main"}})
    expected = f"main @ {base[:7]} with uncommitted changes, saved in the run's git/cyclotron.patch"
    assert training_code(str(run)) == expected


@needs_git
def test_pushed_says_whether_a_remote_branch_has_the_commit(tmp_path):
    root = tmp_path / "repo"
    git = make_repo(root)
    (root / "a.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "a")
    assert _git_state(str(root / "a.py"))["pushed"] is False  # no remote at all
    subprocess.run(["git", "init", "-q", "--bare", str(tmp_path / "origin.git")], check=True)
    git("remote", "add", "origin", str(tmp_path / "origin.git"))
    assert _git_state(str(root / "a.py"))["pushed"] is False
    git("push", "-q", "origin", "main")
    assert _git_state(str(root / "a.py"))["pushed"] is True
    (root / "a.py").write_text("x = 2\n")
    git("commit", "-q", "-am", "b")
    assert _git_state(str(root / "a.py"))["pushed"] is False


@needs_git
def test_a_snapshot_commits_the_working_trees_to_a_branch_without_touching_the_checkout(tmp_path):
    git, submodule, package = cyclotron_with_submodule(tmp_path)
    head, model_head = git("rev-parse", "HEAD").strip(), submodule("rev-parse", "HEAD").strip()
    (package / "task.py").write_text("reward = 2.0\n")
    git("add", "source/pkg/task.py")  # staged, and must stay staged
    (package / "new.py").write_text("x = 1\n")
    edited = '<robot name="asimov_1"><link name="foot"/></robot>'
    (tmp_path / "cyclotron" / "third_party" / "asimov-1" / "model.urdf").write_text(edited)

    logs = []
    taken = prepare_training_code("Asimov1-Velocity-v0", snapshot=True, log=logs.append, package=str(package))
    branch = taken["branch"]
    assert branch.startswith("exp/Asimov1-Velocity-v0/") and f"Committed to branch {branch}" in logs[-1]
    # The checkout is as it was: same branch and commits, the same staged change, the same files.
    assert git("rev-parse", "--abbrev-ref", "HEAD").strip() == "main" and git("rev-parse", "HEAD").strip() == head
    assert git("diff", "--cached", "--name-only").strip() == "source/pkg/task.py"
    assert submodule("rev-parse", "HEAD").strip() == model_head
    assert (package / "task.py").read_text() == "reward = 2.0\n" and (package / "new.py").exists()
    # Each repository with changes has the branch, on top of its HEAD; cyclotron's points at the submodule's.
    model_snapshot = submodule("rev-parse", branch).strip()
    assert submodule("show", f"{branch}:model.urdf") == edited
    assert git("show", f"{branch}:source/pkg/new.py") == "x = 1\n"
    assert git("rev-parse", f"{branch}:third_party/asimov-1").strip() == model_snapshot
    assert git("rev-parse", f"{branch}^").strip() == head

    # The run records the snapshot as its code: committed, on the snapshot branch, made on top of main.
    state = record_code_state(package=str(package), patch_dir=str(tmp_path / "run" / "git"), snapshot=taken)
    code, model = state["cyclotron"], state["submodules"]["third_party/asimov-1"]
    assert code["commit"] == git("rev-parse", branch).strip() and code["branch"] == branch
    assert code["dirty"] is False and code["snapshot_of"] == {"commit": head, "branch": "main"}
    assert model["commit"] == model_snapshot and model["dirty"] is False
    assert not (tmp_path / "run" / "git").exists()
    # The same checkout recorded without the snapshot: each repository's changes in its own patch.
    state = record_code_state(package=str(package), patch_dir=str(tmp_path / "run2" / "git"))
    assert state["cyclotron"]["dirty"] is True and state["submodules"]["third_party/asimov-1"]["dirty"] is True
    assert sorted(os.listdir(tmp_path / "run2" / "git")) == ["asimov-1.patch", "cyclotron.patch"]


@needs_git
def test_training_stops_on_uncommitted_code_unless_it_is_committed_or_allowed(tmp_path, monkeypatch):
    git, _, package = cyclotron_with_submodule(tmp_path)
    logs = []

    def prepare(**kwargs):
        return prepare_training_code("Asimov1-Velocity-v0", log=logs.append, package=str(package), **kwargs)

    # Files in .gitignore are private and never count.
    (tmp_path / "cyclotron" / "logs").mkdir()
    (tmp_path / "cyclotron" / "logs" / "notes.txt").write_text("mine\n")
    assert prepare() is None
    (package / "task.py").write_text("reward = 3.0\n")
    # Without a terminal to ask in, training stops and says how to go on.
    with pytest.raises(SystemExit, match="--snapshot .* --allow-dirty"):
        prepare()
    assert "    " + " M source/pkg/task.py" in logs[-1]
    with pytest.raises(SystemExit, match="Stopped"):
        prepare(interactive=True, ask=lambda question: "n")
    assert prepare(allow_dirty=True) is None and "--allow-dirty" in logs[-1]
    assert git("branch", "--list", "exp/*") == ""
    taken = prepare(interactive=True, ask=lambda question: "y")
    assert list(taken["commits"]) == [os.path.realpath(tmp_path / "cyclotron")]
    # A new file too large to be code isn't committed by a snapshot.
    monkeypatch.setattr("cyclotron.code_state.LARGE_FILE_BYTES", 10)
    (package / "clip.bin").write_bytes(b"x" * 100)
    with pytest.raises(SystemExit, match="bigger than"):
        prepare(snapshot=True)


def test_training_code_status_names_uncommitted_and_unpushed_repositories(tmp_path):
    state = {
        "cyclotron": {"commit": "a" * 40, "branch": "main", "dirty": False, "pushed": True},
        "submodules": {
            "third_party/asimov-1": {"commit": "b" * 40, "branch": None, "dirty": True, "pushed": False},
            "third_party/humanoid-policy-viewer": {"commit": "c" * 40, "initialized": False},
        },
        "dependencies": {
            "isaaclab": {"commit": "d" * 40, "branch": "user/ariel/upperbody-ik", "dirty": True, "pushed": False},
            "rsl-rl-lib": {"submodule": "third_party/rsl_rl"},
        },
    }
    write_code_state(str(tmp_path / "params"), state)
    named = ["third_party/asimov-1 (a detached HEAD @ bbbbbbb)", "isaaclab (user/ariel/upperbody-ik @ ddddddd)"]
    assert training_code_status(str(tmp_path)) == {"uncommitted": named, "unpushed": named}
    # A run from before training checked pushing, with dirtiness unknown: uncommitted, not unpushed.
    write_code_state(str(tmp_path / "params"), {"cyclotron": {"commit": "e" * 40, "branch": "main", "dirty": None}})
    assert training_code_status(str(tmp_path)) == {"uncommitted": ["cyclotron (main @ eeeeeee)"], "unpushed": []}
