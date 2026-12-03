"""Observation terms that are not in ``isaaclab.envs.mdp``.

``terrain_height_scan`` is the *perception interface*: a robot-centred, yaw-aligned height map (base height minus
terrain height minus ``offset``). In simulation it is filled from a RayCaster; on the robot from a LiDAR/depth
elevation map. Corruptions that a real perception stack produces (dropout, bias) are applied here so the policy
does not learn to rely on perfect terrain knowledge.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..rewards.rewards import contact_mask

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import SceneEntityCfg


def corrupt_height_map(
    heights: torch.Tensor, dropout_prob: float, bias_range: tuple[float, float], dropout_value: float = 0.0
) -> torch.Tensor:
    """Per-env constant bias + per-cell dropout (cells replaced by ``dropout_value``)."""
    if bias_range[0] != 0.0 or bias_range[1] != 0.0:
        bias = torch.empty(heights.shape[0], 1, device=heights.device).uniform_(*bias_range)
        heights = heights + bias
    if dropout_prob > 0.0:
        mask = torch.rand_like(heights) < dropout_prob
        heights = torch.where(mask, torch.full_like(heights, dropout_value), heights)
    return heights


def terrain_height_scan(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    offset: float = 0.5,
    dropout_prob: float = 0.0,
    bias_range: tuple[float, float] = (0.0, 0.0),
) -> torch.Tensor:
    """(num_envs, num_rays) height map: ``sensor_z - hit_z - offset`` (clip in the term config)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    heights = sensor.data.pos_w[:, 2].unsqueeze(1) - sensor.data.ray_hits_w[..., 2] - offset
    # rays that miss (e.g. off the terrain border) return inf; treat as "far below"
    heights = torch.nan_to_num(heights, nan=1.0, posinf=1.0, neginf=-1.0)
    return corrupt_height_map(heights, dropout_prob, bias_range)


def wheel_contact(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """(num_envs, num_wheels) float in {0, 1}. Privileged (critic only)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    return contact_mask(sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids], threshold).float()


# ---------------------------------------------------------------------------------------------------------------------
# IMU with a mounting error and gyro bias (sampled per episode by events.randomize_imu_error)
# ---------------------------------------------------------------------------------------------------------------------


def rotation_from_rpy(rpy: torch.Tensor) -> torch.Tensor:
    """(N, 3) roll, pitch, yaw [rad] -> (N, 3, 3) rotation matrices ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    r, p, y = rpy.unbind(-1)
    cr, sr, cp, sp, cy, sy = r.cos(), r.sin(), p.cos(), p.sin(), y.cos(), y.sin()
    row0 = torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], dim=-1)
    row1 = torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], dim=-1)
    row2 = torch.stack([-sp, cp * sr, cp * cr], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def to_imu_frame(vec_b: torch.Tensor, mount_rpy: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """A body-frame vector as measured by an IMU whose frame is the body frame rotated by ``mount_rpy``:
    ``R_mount^T v_b (+ bias)``."""
    out = torch.einsum("nji,nj->ni", rotation_from_rpy(mount_rpy), vec_b)
    return out if bias is None else out + bias


def _imu_error(env: ManagerBasedEnv) -> tuple[torch.Tensor, torch.Tensor]:
    n = env.num_envs
    rpy = getattr(env, "imu_mount_rpy", None)
    bias = getattr(env, "imu_gyro_bias", None)
    if rpy is None:
        rpy = torch.zeros(n, 3, device=env.device)
        bias = torch.zeros(n, 3, device=env.device)
    return rpy, bias


def imu_projected_gravity(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    """Gravity direction in the (mis-mounted) IMU frame."""
    asset = env.scene["robot" if asset_cfg is None else asset_cfg.name]
    rpy, _ = _imu_error(env)
    return to_imu_frame(asset.data.projected_gravity_b, rpy)


def imu_base_ang_vel(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    """Base angular velocity in the (mis-mounted) IMU frame plus the gyro bias [rad/s]."""
    asset = env.scene["robot" if asset_cfg is None else asset_cfg.name]
    rpy, bias = _imu_error(env)
    return to_imu_frame(asset.data.root_ang_vel_b, rpy, bias)


def foot_contact(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, threshold: float = 0.1) -> torch.Tensor:
    """(num_envs, num_feet) float in {0, 1}. Privileged (critic only)."""
    return wheel_contact(env, sensor_cfg, threshold)
