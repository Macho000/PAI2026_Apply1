"""Domain-randomisation events not covered by ``isaaclab.envs.mdp``.

* ``randomize_motor_strength`` -- per-motor torque-constant error of the QDD actuators (``QDDActuator.strength``);
* ``randomize_joint_friction`` -- per-motor Coulomb / viscous friction of the QDD actuators, as absolute values
  (the nominal friction of the Go2-W spec is 0, so a scale would do nothing);
* ``sync_actuator_delay``      -- one command delay per robot shared by every actuator group (the real robot sends
  all motor commands in one packet; ``DelayedPDActuator`` alone samples an independent delay per group);
* ``randomize_rigid_body_inertia`` -- inertia error on top of the mass randomisation (uniform scale per body, which
  keeps the tensor physically valid).

Kp / Kd errors use Isaac Lab's ``randomize_actuator_gains`` and CoM offsets ``randomize_rigid_body_com`` directly.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.actuators import DelayedPDActuator
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from ..actuators.selection import actuator_joints

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


def _sample_actuator_tensor(
    env: ManagerBasedEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg, attr: str, value_range
) -> None:
    """``actuator.<attr>[env, joint] ~ U(value_range)`` for the joints selected by ``asset_cfg``."""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    lo, hi = value_range
    for actuator, local, _ in actuator_joints(asset, asset_cfg.joint_ids, attr):
        tensor = getattr(actuator, attr)
        tensor[env_ids[:, None], local] = torch.empty(len(env_ids), len(local), device=asset.device).uniform_(lo, hi)


def randomize_motor_strength(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    strength_range: tuple[float, float],
) -> None:
    """Sample ``QDDActuator.strength`` uniformly in ``strength_range``, independently per env and motor."""
    _sample_actuator_tensor(env, env_ids, asset_cfg, "strength", strength_range)


def randomize_joint_friction(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    static_range: tuple[float, float],
    viscous_range: tuple[float, float],
) -> None:
    """Sample the actuator friction (absolute values) independently per env and motor: Coulomb [N*m] in
    ``static_range``, viscous [N*m*s/rad] in ``viscous_range``. Use one term per actuator group for group ranges."""
    _sample_actuator_tensor(env, env_ids, asset_cfg, "friction_static", static_range)
    _sample_actuator_tensor(env, env_ids, asset_cfg, "friction_viscous", viscous_range)


class sync_actuator_delay(ManagerTermBase):
    """Give every ``DelayedPDActuator`` of the asset the same random delay per env (use with ``mode="reset"``).

    The range is the actuators' own ``min_delay``..``max_delay`` (physics steps; set in the phase YAML
    ``actuators`` section), which must be equal for all groups. The actuators sample their own delays in
    ``Articulation.reset``; reset events run afterwards and overwrite them.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        self._actuators = [a for a in asset.actuators.values() if isinstance(a, DelayedPDActuator)]
        ranges = {(a.cfg.min_delay, a.cfg.max_delay) for a in self._actuators}
        if len(ranges) > 1:
            raise ValueError(f"sync_actuator_delay: actuator groups have different delay ranges {sorted(ranges)}")
        self._range = ranges.pop() if ranges else (0, 0)

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg) -> None:
        lo, hi = self._range
        if hi == 0 or not self._actuators:
            return
        n = env.scene.num_envs if env_ids is None else len(env_ids)
        lags = torch.randint(lo, hi + 1, (n,), dtype=torch.int, device=env.device)
        for actuator in self._actuators:
            for buffer in (
                actuator.positions_delay_buffer,
                actuator.velocities_delay_buffer,
                actuator.efforts_delay_buffer,
            ):
                buffer.set_time_lag(lags, env_ids)


class randomize_rigid_body_inertia(ManagerTermBase):
    """Scale the inertia tensors of the bodies by a uniform factor per env and body (``mode="startup"`` only).

    Applied to the current inertia, so it composes with ``randomize_rigid_body_mass(recompute_inertia=True)``
    declared before it (mass-proportional scaling, then this error on top).
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        if cfg.mode != "startup":
            raise ValueError("randomize_rigid_body_inertia multiplies the current inertia: use mode='startup'")

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        scale_range: tuple[float, float],
    ) -> None:
        asset: Articulation = env.scene[asset_cfg.name]
        env_ids = torch.arange(env.scene.num_envs) if env_ids is None else env_ids.cpu()
        if asset_cfg.body_ids == slice(None):
            body_ids = torch.arange(asset.num_bodies)
        else:
            body_ids = torch.tensor(asset_cfg.body_ids)
        inertias = asset.root_physx_view.get_inertias()  # (num_envs, num_bodies, 9), CPU
        scale = torch.empty(len(env_ids), len(body_ids), 1).uniform_(*scale_range)
        inertias[env_ids[:, None], body_ids] *= scale
        asset.root_physx_view.set_inertias(inertias, env_ids)


# ---------------------------------------------------------------------------------------------------------------------
# Small legged robot (palm_quad): battery voltage, backlash, armature, IMU mounting error
# ---------------------------------------------------------------------------------------------------------------------


def _qdd_actuators(asset, attr: str):
    return [a for a in asset.actuators.values() if hasattr(a, attr)]


def randomize_battery_voltage(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    voltage_range: tuple[float, float],
    nominal_voltage: float,
) -> None:
    """One battery voltage per robot (shared by every joint): the speed axes of all T-N curves scale with
    ``V / nominal_voltage`` (``QDDActuator.speed_scale``). The sampled voltage is kept in ``env.battery_voltage``."""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    if not hasattr(env, "battery_voltage"):
        env.battery_voltage = torch.full((env.scene.num_envs,), float(nominal_voltage), device=asset.device)
    volts = torch.empty(len(env_ids), device=asset.device).uniform_(*voltage_range)
    env.battery_voltage[env_ids] = volts
    for actuator in _qdd_actuators(asset, "speed_scale"):
        actuator.speed_scale[env_ids] = (volts / nominal_voltage).unsqueeze(-1)


def randomize_backlash(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    play_range_deg: tuple[float, float],
) -> None:
    """Backlash per robot and joint, uniform in ``play_range_deg`` (full play at the output shaft, degrees).
    Enables the backlash state of the actuators (``QDDActuator.backlash_enabled``) when the range is non-zero."""
    _sample_actuator_tensor(
        env, env_ids, asset_cfg, "half_play", (math.radians(play_range_deg[0]) / 2, math.radians(play_range_deg[1]) / 2)
    )
    if play_range_deg[1] > 0:
        asset: Articulation = env.scene[asset_cfg.name]
        for actuator in _qdd_actuators(asset, "half_play"):
            actuator.backlash_enabled = True


class randomize_armature(ManagerTermBase):
    """Scale the armature (reflected rotor + gear inertia) per robot and joint (``mode="startup"``): written to
    PhysX and to ``QDDActuator.motor_inertia`` (the inertia moving inside the backlash) together."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        if cfg.mode != "startup":
            raise ValueError("randomize_armature writes PhysX joint properties: use mode='startup'")

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        scale_range: tuple[float, float],
    ) -> None:
        asset: Articulation = env.scene[asset_cfg.name]
        if env_ids is None:
            env_ids = torch.arange(env.scene.num_envs, device=asset.device)
        armature = asset.data.default_joint_armature.clone()
        for actuator, local, _ in actuator_joints(asset, asset_cfg.joint_ids, "motor_inertia"):
            scale = torch.empty(len(env_ids), len(local), device=asset.device).uniform_(*scale_range)
            actuator.motor_inertia[env_ids[:, None], local] = actuator.armature[env_ids[:, None], local] * scale
            joints = actuator.joint_indices
            joint_ids = torch.arange(asset.num_joints, device=asset.device)[joints][local]
            armature[env_ids[:, None], joint_ids] = actuator.motor_inertia[env_ids[:, None], local]
        asset.write_joint_armature_to_sim(armature[env_ids], env_ids=env_ids)


def randomize_imu_error(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    rpy_range_deg: tuple[float, float],
    gyro_bias_range: tuple[float, float],
) -> None:
    """Per-episode IMU mounting error (roll / pitch / yaw, each uniform in ``rpy_range_deg``) and gyro bias
    [rad/s] per axis. Stored in ``env.imu_mount_rpy`` / ``env.imu_gyro_bias`` (num_envs, 3) and applied by
    ``observations.imu_projected_gravity`` / ``imu_base_ang_vel``."""
    n = env.scene.num_envs
    if not hasattr(env, "imu_mount_rpy"):
        env.imu_mount_rpy = torch.zeros(n, 3, device=env.device)
        env.imu_gyro_bias = torch.zeros(n, 3, device=env.device)
    if env_ids is None:
        env_ids = torch.arange(n, device=env.device)
    lo, hi = math.radians(rpy_range_deg[0]), math.radians(rpy_range_deg[1])
    env.imu_mount_rpy[env_ids] = torch.empty(len(env_ids), 3, device=env.device).uniform_(lo, hi)
    env.imu_gyro_bias[env_ids] = torch.empty(len(env_ids), 3, device=env.device).uniform_(*gyro_bias_range)
