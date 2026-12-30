from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.managers.manager_term_cfg import ObservationTermCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def _soles(env: ManagerBasedRLEnv, soles, count: int) -> torch.Tensor:
    """The sole points, one per foot in ``asset_cfg``'s order, as a (1, feet, 3) tensor."""
    if soles is None or len(soles) != count:
        raise ValueError(
            f"Expected one sole point per foot ({count}), got {soles!r}: the task's apply_hardware_model sets them"
            " from the urdf"
        )
    return torch.tensor(soles, dtype=torch.float32, device=env.device).unsqueeze(0)


def foot_pos_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, soles) -> torch.Tensor:
    """World position of each foot's sole point (``soles``: per foot, in its link's frame, from the urdf)."""
    asset: Articulation = env.scene[asset_cfg.name]
    pos = asset.data.body_link_pos_w.torch[:, asset_cfg.body_ids]
    quat = asset.data.body_link_quat_w.torch[:, asset_cfg.body_ids]
    off = _soles(env, soles, pos.shape[1]).expand(pos.shape[0], -1, -1)
    return pos + math_utils.quat_apply(quat, off)


def foot_vel_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, soles) -> torch.Tensor:
    """World velocity of each foot's sole point."""
    asset: Articulation = env.scene[asset_cfg.name]
    quat = asset.data.body_link_quat_w.torch[:, asset_cfg.body_ids]
    lin_vel = asset.data.body_link_lin_vel_w.torch[:, asset_cfg.body_ids]
    ang_vel = asset.data.body_link_ang_vel_w.torch[:, asset_cfg.body_ids]
    off = _soles(env, soles, quat.shape[1]).expand(quat.shape[0], -1, -1)
    r = math_utils.quat_apply(quat, off)
    return lin_vel + torch.cross(ang_vel, r, dim=-1)


def foot_height(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, soles) -> torch.Tensor:
    return foot_pos_w(env, asset_cfg, soles)[:, :, 2]


def _imu_body(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mounting) -> tuple[torch.Tensor, torch.Tensor]:
    """The quaternions (x, y, z, w) of the IMU frame in the world and of the IMU in its body, for every environment."""
    asset: Articulation = env.scene[asset_cfg.name]
    ids = asset_cfg.body_ids
    if isinstance(ids, slice) or len(ids) != 1 or mounting is None:
        raise ValueError(
            f"The IMU terms read one body with its mounting ({asset_cfg.body_names}, {mounting}): the task's"
            " apply_hardware_model sets them from the urdf"
        )
    body_quat = asset.data.body_link_quat_w.torch[:, ids[0]]
    mount = torch.tensor(mounting, dtype=body_quat.dtype, device=env.device).expand_as(body_quat)
    return body_quat, mount


def imu_ang_vel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mounting) -> torch.Tensor:
    """Angular velocity in the IMU's frame, as its gyro reads it: the IMU's body (``asset_cfg``) and its orientation
    there (``mounting``, x y z w) are the urdf's ``imu_link``."""
    asset: Articulation = env.scene[asset_cfg.name]
    body_quat, mount = _imu_body(env, asset_cfg, mounting)
    ang_vel_w = asset.data.body_link_ang_vel_w.torch[:, asset_cfg.body_ids[0]]
    return math_utils.quat_apply_inverse(mount, math_utils.quat_apply_inverse(body_quat, ang_vel_w))


def imu_projected_gravity(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mounting) -> torch.Tensor:
    """The gravity direction in the IMU's frame, as its orientation estimate gives it."""
    body_quat, mount = _imu_body(env, asset_cfg, mounting)
    down = torch.tensor((0.0, 0.0, -1.0), dtype=body_quat.dtype, device=env.device).expand(body_quat.shape[0], 3)
    return math_utils.quat_apply_inverse(mount, math_utils.quat_apply_inverse(body_quat, down))


def foot_air_time(env: ManagerBasedRLEnv, sensor_name: str) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_name]
    return sensor.data.current_air_time.torch


def foot_contact(
    env: ManagerBasedRLEnv, sensor_name: str, force_threshold: float = 1.0
) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_name]
    return (sensor.data.net_normal_forces_w.torch.norm(dim=-1) > force_threshold).float()


def foot_contact_forces(env: ManagerBasedRLEnv, sensor_name: str) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_name]
    return sensor.data.net_normal_forces_w.torch.reshape(env.num_envs, -1)


class delayed_obs(ManagerTermBase):
    """An IMU reading, delayed by a lag drawn per environment at reset. ``asset_cfg`` and ``mounting`` name where the
    IMU is (the urdf's ``imu_link``)."""

    _QUANTITIES = {
        "imu_ang_vel": imu_ang_vel,
        "imu_projected_gravity": imu_projected_gravity,
    }

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._min_lag = int(cfg.params["min_lag"])
        self._max_lag = int(cfg.params["max_lag"])
        self._fn = self._QUANTITIES[cfg.params["quantity"]]
        self._lags = torch.randint(
            self._min_lag, self._max_lag + 1, (env.num_envs,), device=env.device
        )
        self._buffer: torch.Tensor | None = None
        self._pending_reset: torch.Tensor | None = None

    def reset(self, env_ids: torch.Tensor | None = None):
        # None or a slice when every environment is reset.
        env_ids = torch.arange(self._env.num_envs, device=self._env.device)[slice(None) if env_ids is None else env_ids]
        self._lags[env_ids] = torch.randint(
            self._min_lag, self._max_lag + 1, (len(env_ids),), device=self._env.device
        )
        self._pending_reset = env_ids

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        quantity: str,
        min_lag: int,
        max_lag: int,
        asset_cfg: SceneEntityCfg,
        mounting,
    ) -> torch.Tensor:
        value = self._fn(env, asset_cfg, mounting)
        if self._buffer is None:
            self._buffer = value.unsqueeze(1).repeat(1, self._max_lag + 1, 1)
        else:
            self._buffer = torch.roll(self._buffer, shifts=1, dims=1)
            self._buffer[:, 0] = value
        if self._pending_reset is not None:
            self._buffer[self._pending_reset] = value[self._pending_reset].unsqueeze(1)
            self._pending_reset = None
        env_ids = torch.arange(env.num_envs, device=env.device)
        return self._buffer[env_ids, self._lags]
