# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from .upper_body_motion import UpperBodyMotionSampler

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    ranges: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    action_name: str | None = "joint_pos",
):

    asset: Articulation = env.scene[asset_cfg.name]
    # None or a slice when every environment is reset.
    env_ids = torch.arange(env.scene.num_envs, device=asset.device)[slice(None) if env_ids is None else env_ids]

    if not hasattr(asset.data, "nominal_default_joint_pos"):
        asset.data.nominal_default_joint_pos = asset.data.default_joint_pos.torch.clone()

    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
        num_joints = asset.num_joints
        joint_ids = torch.arange(num_joints, device=asset.device)
    else:
        joint_ids = torch.as_tensor(joint_ids, device=asset.device)

    offsets = torch.empty(
        (len(env_ids), len(joint_ids)), device=asset.device
    ).uniform_(ranges[0], ranges[1])
    asset.data.default_joint_pos.torch[env_ids[:, None], joint_ids] += offsets

    if action_name is not None and hasattr(env, "action_manager"):
        try:
            term = env.action_manager.get_term(action_name)
        except (KeyError, ValueError):
            return
        offset = getattr(term, "_offset", None)
        if isinstance(offset, torch.Tensor):
            term._offset = asset.data.default_joint_pos.torch[:, term._joint_ids].clone()


class randomize_upper_body_motion(ManagerTermBase):
    """Drive the joints the policy doesn't control (``asset_cfg``) along sampled motion it must balance against.

    Every control step, each environment's targets advance along :class:`UpperBodyMotionSampler`'s moves and holds
    (``motion_config``); they are written as the joints' PD position targets, which their actuators track. A reset
    restarts the selected environments from the pose they reset to.
    """

    def __init__(self, cfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset: Articulation = env.scene[asset_cfg.name]
        self.joint_ids = torch.arange(self.asset.num_joints, device=self.asset.device)[asset_cfg.joint_ids]
        self.sampler = UpperBodyMotionSampler(
            [self.asset.joint_names[i] for i in self.joint_ids.tolist()],
            self.asset.data.default_joint_pos.torch[:, self.joint_ids],
            self.asset.data.soft_joint_pos_limits.torch[:, self.joint_ids],
            **cfg.params["motion_config"],
        )
        self.reset()

    def _write(self, targets: torch.Tensor, ids: torch.Tensor) -> None:
        self.asset.actuators.target_command.set_position_index(value=targets, joint_ids=self.joint_ids, env_ids=ids)

    def reset(self, env_ids=None):
        ids = self.sampler._ids(env_ids)
        current = self.asset.data.joint_pos.torch[ids[:, None], self.joint_ids]
        defaults = self.asset.data.default_joint_pos.torch[ids[:, None], self.joint_ids]
        self.sampler.reset(ids, current, defaults)
        self._write(current, ids)

    def __call__(self, env: ManagerBasedEnv, env_ids, asset_cfg: SceneEntityCfg, motion_config: dict):
        ids = self.sampler._ids(env_ids)
        self._write(self.sampler.advance(env.step_dt, ids), ids)
