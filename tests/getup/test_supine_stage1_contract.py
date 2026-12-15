import torch

from cyclotron.tasks.getup.agents.rsl_rl_ppo_cfg import (
    Asimov1GetUpSupineAssistBandsPPORunnerCfg,
    Asimov1GetUpSupineCanonicalPPORunnerCfg,
    Asimov1GetUpSupineStage1PPORunnerCfg,
)
from cyclotron.tasks.getup.getup_env_cfg import (
    Asimov1GetUpSupineAssistBandsEnvCfg,
    Asimov1GetUpSupineCanonicalEnvCfg,
    Asimov1GetUpSupineCanonicalEnvCfg_PLAY,
    Asimov1GetUpSupineStage1EnvCfg,
    Asimov1GetUpSupineStage1EnvCfg_PLAY,
)
from cyclotron.tasks.getup.mdp.assist import AssistForceAction
from cyclotron.tasks.getup.mdp.resets import reset_fixed_supine_state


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
    env_cfg = Asimov1GetUpSupineCanonicalEnvCfg_PLAY()

    assert env_cfg.scene.num_envs == 1
    assert env_cfg.events.reset_fallen.func is reset_fixed_supine_state
    assert env_cfg.actions.assist.initial_scale == 0.0
    assert env_cfg.actions.assist.unassisted_fraction == 1.0
    assert env_cfg.observations.policy.enable_corruption is False
    assert env_cfg.curriculum is None
