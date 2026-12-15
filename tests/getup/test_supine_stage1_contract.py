import hashlib
from pathlib import Path

import torch

from cyclotron.assets.robots.asimov_1 import ASIMOV_1_JOINT_NAMES
from cyclotron.tasks.getup.agents.rsl_rl_ppo_cfg import (
    Asimov1GetUpSupineAssistBandsPPORunnerCfg,
    Asimov1GetUpSupineCanonicalPPORunnerCfg,
    Asimov1GetUpSupineCanonicalZeroAssistPPORunnerCfg,
    Asimov1GetUpSupineCanonicalTorsoShapedPPORunnerCfg,
    Asimov1GetUpSupineReferenceTrackPPORunnerCfg,
    Asimov1GetUpSupineStage1PPORunnerCfg,
)
from cyclotron.tasks.getup.getup_env_cfg import (
    Asimov1GetUpSupineAssistBandsEnvCfg,
    Asimov1GetUpSupineCanonicalEnvCfg,
    Asimov1GetUpSupineCanonicalEnvCfg_PLAY,
    Asimov1GetUpSupineCanonicalZeroAssistEnvCfg,
    Asimov1GetUpSupineCanonicalTorsoShapedEnvCfg,
    Asimov1GetUpSupineReferenceTrackEnvCfg,
    Asimov1GetUpSupineReferenceTrackEnvCfg_PLAY,
    Asimov1GetUpSupineStage1EnvCfg,
    Asimov1GetUpSupineStage1EnvCfg_PLAY,
)
from cyclotron.tasks.getup.mdp.assist import AssistForceAction
from cyclotron.tasks.getup.mdp.resets import reset_fixed_supine_state
from cyclotron.tasks.getup.mdp.reference import load_reference, reset_reference_supine_state
from cyclotron.tasks.getup.mdp.rewards import _torso_rise_quality_from_measurements


def test_supine_stage1_training_contract():
    """The first learning run must sample only training-split supine poses and save every 50 iterations."""
    env_cfg = Asimov1GetUpSupineStage1EnvCfg()
    runner_cfg = Asimov1GetUpSupineStage1PPORunnerCfg()

    category_probs = env_cfg.events.reset_fallen.params["category_probs"]
    assert category_probs["supine"] == 1.0
    assert sum(category_probs.values()) == 1.0
    assert env_cfg.curriculum.categories is None
    assert env_cfg.curriculum.persist.params["save_interval"] == 50
    assert runner_cfg.max_iterations == 500
    assert runner_cfg.save_interval == 50


def test_supine_stage1_play_contract():
    """Held-out evaluation must remain zero-assist, noise-free, and limited to the supine category."""
    env_cfg = Asimov1GetUpSupineStage1EnvCfg_PLAY()

    category_probs = env_cfg.events.reset_fallen.params["category_probs"]
    assert category_probs["supine"] == 1.0
    assert sum(category_probs.values()) == 1.0
    assert env_cfg.actions.assist.initial_scale == 0.0
    assert env_cfg.actions.assist.unassisted_fraction == 1.0
    assert env_cfg.observations.policy.enable_corruption is False
    assert env_cfg.curriculum is None
    reset_params = env_cfg.events.reset_fallen.params
    assert reset_params["assignment"] == "round_robin"
    assert reset_params["cache_assignment"] == "round_robin"
    assert reset_params["mirror_prob"] == 0.0
    assert reset_params["xy_range"] == 0.0


def test_supine_assist_bands_change_only_the_curriculum_contract():
    """The A/B variant must expose all four fixed bands without changing the learning budget or held-out task."""
    baseline = Asimov1GetUpSupineStage1EnvCfg()
    bands = Asimov1GetUpSupineAssistBandsEnvCfg()
    runner = Asimov1GetUpSupineAssistBandsPPORunnerCfg()

    assert bands.actions.assist.scale_bands == (1.0, 0.66, 0.33, 0.0)
    assert bands.actions.assist.initial_scale == baseline.actions.assist.initial_scale == 1.0
    assert bands.actions.assist.unassisted_fraction == 0.0
    assert bands.curriculum.assist is None
    assert bands.events.reset_fallen.params == baseline.events.reset_fallen.params
    assert bands.rewards == baseline.rewards
    assert runner.max_iterations == 500
    assert runner.save_interval == 50
    assert runner.experiment_name == "asimov1_getup_supine_assist_bands"


def test_assist_bands_are_permanent_and_balanced_by_environment_index():
    """Round-robin assignment must give a 256-env batch exactly 64 copies of every support level."""

    class DummyAction:
        num_envs = 256
        device = "cpu"

    scales = AssistForceAction._make_band_scales(DummyAction(), (1.0, 0.66, 0.33, 0.0))
    assert torch.allclose(scales[:8], torch.tensor([1.0, 0.66, 0.33, 0.0] * 2))
    unique, counts = scales.unique(return_counts=True)
    assert torch.allclose(unique, torch.tensor([0.0, 0.33, 0.66, 1.0]))
    assert counts.tolist() == [64, 64, 64, 64]


def test_canonical_discovery_changes_only_the_pose_and_assistance_distribution():
    """Canonical discovery keeps the learning contract but removes pose and support mixtures."""
    env_cfg = Asimov1GetUpSupineCanonicalEnvCfg()
    runner_cfg = Asimov1GetUpSupineCanonicalPPORunnerCfg()

    assert env_cfg.scene.num_envs == 256
    assert env_cfg.events.reset_fallen.func is reset_fixed_supine_state
    assert env_cfg.actions.assist.initial_scale == 1.0
    assert env_cfg.actions.assist.unassisted_fraction == 0.0
    assert env_cfg.actions.assist.scale_bands is None
    assert env_cfg.curriculum.assist is not None
    assert env_cfg.curriculum.categories is None
    assert env_cfg.curriculum.widen_dr is None
    assert env_cfg.curriculum.persist.params["save_interval"] == 50
    assert runner_cfg.max_iterations == 500
    assert runner_cfg.save_interval == 50
    assert runner_cfg.experiment_name == "asimov1_getup_supine_canonical"


def test_canonical_play_is_the_same_fixed_pose_without_assistance():
    """The canonical exam uses the same fixed reset while removing every source of support and observation noise."""
    env_cfg = Asimov1GetUpSupineCanonicalEnvCfg_PLAY()

    assert env_cfg.scene.num_envs == 1
    assert env_cfg.events.reset_fallen.func is reset_fixed_supine_state
    assert env_cfg.actions.assist.initial_scale == 0.0
    assert env_cfg.actions.assist.unassisted_fraction == 1.0
    assert env_cfg.observations.policy.enable_corruption is False
    assert env_cfg.curriculum is None


def test_canonical_zero_assist_changes_only_the_support_contract():
    """The A/B control preserves pose, rewards and learning budget while keeping torso support at zero."""
    assisted = Asimov1GetUpSupineCanonicalEnvCfg()
    zero_assist = Asimov1GetUpSupineCanonicalZeroAssistEnvCfg()
    runner = Asimov1GetUpSupineCanonicalZeroAssistPPORunnerCfg()

    assert zero_assist.events.reset_fallen.func is assisted.events.reset_fallen.func is reset_fixed_supine_state
    assert zero_assist.rewards == assisted.rewards
    assert zero_assist.actions.assist.initial_scale == 0.0
    assert zero_assist.actions.assist.unassisted_fraction == 1.0
    assert zero_assist.actions.assist.scale_bands is None
    assert zero_assist.curriculum.assist is None
    assert zero_assist.curriculum.categories is assisted.curriculum.categories is None
    assert zero_assist.curriculum.widen_dr is assisted.curriculum.widen_dr is None
    assert runner.max_iterations == 500
    assert runner.save_interval == 50
    assert runner.experiment_name == "asimov1_getup_supine_canonical_zero_assist"


def test_torso_rise_quality_is_smooth_and_requires_clearance_plus_orientation():
    """A horizontal torso keeps a small discovery gradient but cannot earn full torso-rise credit."""
    heights = torch.tensor([0.08, 0.315, 0.55, 0.55])
    upright = torch.tensor([0.5, 0.5, 0.5, 1.0])
    quality = _torso_rise_quality_from_measurements(heights, upright)

    assert torch.allclose(quality, torch.tensor([0.0, 0.1, 0.2, 1.0]))
    assert torch.all(quality[1:] > quality[:-1])


def test_torso_shaped_discovery_changes_only_the_reward_contract():
    """The shaping A/B preserves dynamics and budget while coupling pelvis credit to torso rise."""
    control = Asimov1GetUpSupineCanonicalZeroAssistEnvCfg()
    shaped = Asimov1GetUpSupineCanonicalTorsoShapedEnvCfg()
    runner = Asimov1GetUpSupineCanonicalTorsoShapedPPORunnerCfg()

    assert shaped.events.reset_fallen.func is control.events.reset_fallen.func is reset_fixed_supine_state
    assert shaped.actions == control.actions
    assert shaped.curriculum == control.curriculum
    assert shaped.rewards.height_coarse.func.__name__ == "height_exp_torso_gated"
    assert shaped.rewards.height_medium.func.__name__ == "height_exp_torso_gated"
    assert shaped.rewards.height_fine.func.__name__ == "height_exp_torso_gated"
    assert shaped.rewards.height_record.func.__name__ == "height_record_torso_gated"
    assert shaped.rewards.torso_rise.func.__name__ == "torso_rise_quality"
    assert shaped.rewards.torso_rise.weight == 8.0
    assert runner.max_iterations == 500
    assert runner.save_interval == 50
    assert runner.experiment_name == "asimov1_getup_supine_canonical_torso_shaped"


def test_humanup_reference_is_asimov_ordered_and_ends_at_the_standing_pose():
    """The immutable reference must cover every Asimov joint and end at the robot's own stable default pose."""
    joint_pos, height_progress, joint_names = load_reference()

    assert joint_pos.shape == (58, 23)
    assert height_progress.shape == (58,)
    assert tuple(joint_names) == tuple(ASIMOV_1_JOINT_NAMES)
    assert height_progress[0] == 0.0
    assert height_progress[-1] == 1.0
    assert joint_pos[:, joint_names.index("right_wrist_yaw_joint")].max() == 0.0
    assert joint_pos[:, joint_names.index("left_wrist_yaw_joint")].max() == 0.0


def test_openhorizon_getup_policy_matches_the_reviewed_public_revision():
    """The imported Asimov-specific controller and interface must remain byte-identical to the reviewed release."""
    root = Path(__file__).resolve().parents[2] / "source/cyclotron/cyclotron/tasks/getup/policies/openhorizon"
    expected = {
        "policies/getup.onnx": "aa43dfcbae7bdee333c97202b6159642c4c6ad0612ba85b853a7952d6ef6c717",
        "policies/getup_policy_spec.json": "d14a63107d900b9cfa0bceac6d0e8d0e28fedaa6234fca29c9ef63a03b06137c",
        "run_policy_mujoco.py": "a9743c6e99eefe26bf667bc305ee9b21a6fa45211d28357c2da5b7527e09bc19",
    }
    for relative_path, expected_hash in expected.items():
        assert hashlib.sha256((root / relative_path).read_bytes()).hexdigest() == expected_hash


def test_reference_tracking_keeps_zero_assist_physics_and_exposes_a_moving_target():
    """Stage-II imitation supplies a reference signal without restoring the support harness."""
    env_cfg = Asimov1GetUpSupineReferenceTrackEnvCfg()
    play_cfg = Asimov1GetUpSupineReferenceTrackEnvCfg_PLAY()
    runner = Asimov1GetUpSupineReferenceTrackPPORunnerCfg()

    assert env_cfg.events.reset_fallen.func is reset_reference_supine_state
    assert env_cfg.actions.assist.initial_scale == 0.0
    assert env_cfg.actions.assist.unassisted_fraction == 1.0
    assert env_cfg.curriculum.assist is None
    assert env_cfg.observations.policy.reference_phase.func.__name__ == "reference_phase"
    assert env_cfg.observations.policy.reference_joint_error.func.__name__ == "reference_joint_error_obs"
    assert env_cfg.rewards.reference_joint_tracking.weight == 16.0
    assert env_cfg.rewards.reference_torso_height.weight == 4.0
    assert env_cfg.rewards.reference_torso_tilt.func.__name__ == "reference_torso_tilt_tracking"
    assert env_cfg.rewards.reference_torso_tilt.weight == 12.0
    assert play_cfg.scene.num_envs == 1
    assert play_cfg.observations.policy.enable_corruption is False
    assert play_cfg.curriculum is None
    assert runner.max_iterations == 5000
    assert runner.save_interval == 250
