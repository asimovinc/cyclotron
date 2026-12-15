import torch

from cyclotron.tasks.getup.agents.rsl_rl_ppo_cfg import (
    Asimov1GetUpSupineAssistBandsPPORunnerCfg,
    Asimov1GetUpSupineCanonicalPPORunnerCfg,
    Asimov1GetUpSupineCanonicalZeroAssistPPORunnerCfg,
    Asimov1GetUpSupineCanonicalTorsoShapedPPORunnerCfg,
    Asimov1GetUpSupineStage1PPORunnerCfg,
)
from cyclotron.tasks.getup.getup_env_cfg import (
    Asimov1GetUpSupineAssistBandsEnvCfg,
    Asimov1GetUpSupineCanonicalEnvCfg,
    Asimov1GetUpSupineCanonicalEnvCfg_PLAY,
    Asimov1GetUpSupineCanonicalZeroAssistEnvCfg,
    Asimov1GetUpSupineCanonicalTorsoShapedEnvCfg,
    Asimov1GetUpSupineStage1EnvCfg,
    Asimov1GetUpSupineStage1EnvCfg_PLAY,
)
from cyclotron.tasks.getup.mdp.assist import AssistForceAction
from cyclotron.tasks.getup.mdp.resets import reset_fixed_supine_state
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
