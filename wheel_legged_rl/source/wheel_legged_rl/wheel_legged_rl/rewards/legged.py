"""Reward terms for robots without wheels (palm_quad quadruped and its stand-on-the-rear-legs mode).

The math is in ``*_from_tensors`` helpers so that it is unit-tested without Isaac Sim.

* ``feet_air_time``   -- reward steps whose swing lasted longer than ``threshold`` (only while commanded to move);
  prepared with weight 0 for the quadruped (hypothesis: without wheels it lifts its feet anyway; checked by the
  ``foot_clearance`` criterion) and on from the start for the biped mode;
* ``feet_slide``      -- horizontal speed of the feet in contact;
* ``stand_still_legs``-- leg deviation from the default pose while the command is zero;
* ``gravity_alignment`` -- ``||g_b - g_target||^2`` (the biped mode wants the body upright, nose up: ``g_b = -x``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .rewards import contact_mask, quat_rotate, stand_still_from_tensors

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg


def feet_air_time_from_tensors(
    first_contact: torch.Tensor,
    last_air_time: torch.Tensor,
    command: torch.Tensor,
    threshold: float,
    min_command: float = 0.1,
) -> torch.Tensor:
    """sum over feet of ``(air_time - threshold) * first_contact``, zero when ``||command|| < min_command``."""
    reward = ((last_air_time - threshold) * first_contact.float()).sum(dim=-1)
    return reward * (command.norm(dim=-1) >= min_command)


def feet_slide_from_tensors(foot_vel_w: torch.Tensor, in_contact: torch.Tensor) -> torch.Tensor:
    """sum over feet in contact of the horizontal foot speed [m/s]."""
    return (foot_vel_w[..., :2].norm(dim=-1) * in_contact.float()).sum(dim=-1)


def gravity_alignment_from_tensors(projected_gravity: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (projected_gravity - target).square().sum(dim=-1)


def foot_clearance_from_heights(foot_z: torch.Tensor, ground_z: torch.Tensor, in_contact: torch.Tensor) -> torch.Tensor:
    """Height of the swing feet above the ground (0 for feet in contact)."""
    return (foot_z - ground_z).clamp(min=0.0) * (~in_contact).float()


# ---------------------------------------------------------------------------------------------------------------------
# Isaac Lab terms
# ---------------------------------------------------------------------------------------------------------------------


def feet_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.1,
    min_command: float = 0.1,
) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    return feet_air_time_from_tensors(
        first_contact, last_air_time, env.command_manager.get_command(command_name), threshold, min_command
    )


def feet_slide(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, contact_threshold: float = 0.1
) -> torch.Tensor:
    """``asset_cfg.body_names`` and ``sensor_cfg.body_names`` = the feet, same order."""
    sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    in_contact = contact_mask(sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids], contact_threshold)
    return feet_slide_from_tensors(asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids], in_contact)


def stand_still_legs(
    env: ManagerBasedRLEnv, command_name: str, leg_cfg: SceneEntityCfg, command_threshold: float = 0.02
) -> torch.Tensor:
    asset = env.scene[leg_cfg.name]
    pos = asset.data.joint_pos[:, leg_cfg.joint_ids]
    return stand_still_from_tensors(
        env.command_manager.get_command(command_name),
        pos,
        asset.data.default_joint_pos[:, leg_cfg.joint_ids],
        torch.zeros_like(pos[:, :1]),
        command_threshold,
        0.0,
    )


def gravity_alignment(
    env: ManagerBasedRLEnv, target: tuple[float, float, float] = (0.0, 0.0, -1.0), asset_name: str = "robot"
) -> torch.Tensor:
    asset = env.scene[asset_name]
    t = torch.tensor(target, device=env.device, dtype=torch.float).expand_as(asset.data.projected_gravity_b)
    return gravity_alignment_from_tensors(asset.data.projected_gravity_b, t)


def torque_utilization_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, peak: float = 1.0) -> torch.Tensor:
    """sum over joints of (applied torque / peak)^2 -- a scale-free torque penalty for small actuators."""
    asset = env.scene[asset_cfg.name]
    return (asset.data.applied_torque[:, asset_cfg.joint_ids] / peak).square().sum(dim=-1)


# ---------------------------------------------------------------------------------------------------------------------
# Heading-frame velocity (biped mode: the body x axis points up, so the body frame is not the walking frame)
# ---------------------------------------------------------------------------------------------------------------------


def heading_frame_velocity(quat_w: torch.Tensor, lin_vel_w: torch.Tensor, forward_axis_b: torch.Tensor) -> torch.Tensor:
    """(N, 2) planar velocity along / across the heading. The heading is ``forward_axis_b`` (a body axis) rotated to
    the world and projected on the ground: the body x axis for walking on four legs, the belly (-z) when standing
    on the rear legs nose up."""
    fwd = quat_rotate(quat_w, forward_axis_b.expand(quat_w.shape[0], 3))
    fwd = torch.stack([fwd[:, 0], fwd[:, 1]], dim=-1)
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    left = torch.stack([-fwd[:, 1], fwd[:, 0]], dim=-1)
    v = lin_vel_w[:, :2]
    return torch.stack([(v * fwd).sum(-1), (v * left).sum(-1)], dim=-1)


def track_lin_vel_heading_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    forward_axis: tuple[float, float, float] = (0.0, 0.0, -1.0),
    asset_name: str = "robot",
) -> torch.Tensor:
    asset = env.scene[asset_name]
    axis = torch.tensor(forward_axis, device=env.device, dtype=torch.float)
    v = heading_frame_velocity(asset.data.root_quat_w, asset.data.root_lin_vel_w, axis)
    err = (env.command_manager.get_command(command_name)[:, :2] - v).square().sum(dim=-1)
    return torch.exp(-err / std**2)


def track_ang_vel_world_z_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, asset_name: str = "robot"
) -> torch.Tensor:
    asset = env.scene[asset_name]
    err = (env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_w[:, 2]).square()
    return torch.exp(-err / std**2)
