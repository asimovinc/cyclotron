from cyclotron.tasks.getup.agents.rsl_rl_ppo_cfg import Asimov1GetUpSupineStage1PPORunnerCfg
from cyclotron.tasks.getup.getup_env_cfg import (
    Asimov1GetUpSupineStage1EnvCfg,
    Asimov1GetUpSupineStage1EnvCfg_PLAY,
)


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
