"""``ManagerBasedRLEnv`` for wheel-less legged robots: zero-weight reward pruning + foot / actuator diagnostics.

Diagnostics (``Diagnostics/<name>`` in ``extras["log"]``, forwarded to TensorBoard / W&B by rsl_rl):

* ``fall_rate``, ``mech_power``, ``cost_of_transport``, ``base_speed``, ``action_rate`` (as for the wheel-leg env);
* ``foot_contact_ratio``, ``foot_slip_speed`` (horizontal speed of feet in contact);
* ``foot_clearance``: mean peak height of the swing feet above flat ground (the "shuffling" check; the criterion of
  WP4 is >= 5 mm);
* ``base_height_ratio``: base height / nominal stance height;
* ``torque_utilization_p95``: 95th percentile of |motor torque| / peak (motoring Y1 x strength);
* ``over_knee_speed_ratio``: fraction of joint samples whose motor speed exceeds the (voltage-scaled) knee X1.

Motor torque / speed = :func:`actuator_motor_state` (equal to the joint values without backlash).
"""

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv

from ..evaluation.diagnostics import RollingRatio, cost_of_transport
from ..rewards.rewards import contact_mask, mechanical_power_from_tensors
from .legged_env_cfg import LeggedEnvCfg
from .wheel_legged_env import prune_zero_weight_rewards


def actuator_limits(robot) -> tuple[torch.Tensor, torch.Tensor]:
    """(num_envs, num_joints) nominal Y1 (peak motoring torque x strength) and X1 x speed_scale of every joint."""
    peak = torch.zeros(robot.num_instances, robot.num_joints, device=robot.device)
    knee = torch.full_like(peak, float("inf"))
    for act in robot.actuators.values():
        if not hasattr(act, "_y1"):
            continue
        idx = act.joint_indices
        peak[:, idx] = act._y1 * act.strength
        knee[:, idx] = act._x1 * act.speed_scale
    return peak, knee


def actuator_motor_state(robot) -> tuple[torch.Tensor, torch.Tensor]:
    """(num_envs, num_joints) motor torque and motor-side speed (output-referred) of the QDD actuators; the PhysX
    applied torque / joint speed for other joints. Differs from the joint values only with backlash."""
    torque = robot.data.applied_torque.clone()
    vel = robot.data.joint_vel.clone()
    for act in robot.actuators.values():
        if hasattr(act, "motor_effort"):
            idx = act.joint_indices
            torque[:, idx] = act.motor_effort
            vel[:, idx] = torch.where(torch.isnan(act.motor_vel), vel[:, idx], act.motor_vel)
    return torque, vel


class LeggedEnv(ManagerBasedRLEnv):
    cfg: LeggedEnvCfg

    def __init__(self, cfg: LeggedEnvCfg, render_mode: str | None = None, **kwargs):
        self.disabled_rewards = prune_zero_weight_rewards(cfg)
        super().__init__(cfg, render_mode, **kwargs)
        robot = self.scene["robot"]
        wl = self.cfg.wl
        self._robot = robot
        self._leg_ids, _ = robot.find_joints(wl.leg_joint_names, preserve_order=False)
        self._foot_body_ids, _ = robot.find_bodies(wl.foot_body_names, preserve_order=True)
        self._contact = self.scene.sensors["contact_forces"]
        self._foot_sensor_ids, _ = self._contact.find_bodies(wl.foot_body_names, preserve_order=True)
        self._mass = float(robot.root_physx_view.get_masses().sum(dim=1).mean())
        self._fall_rate = RollingRatio(window=int(self.max_episode_length))
        n, f = self.num_envs, len(self._foot_body_ids)
        self._swing_peak = torch.zeros(n, f, device=self.device)
        self._clearance_sum = torch.zeros((), device=self.device)
        self._clearance_count = torch.zeros((), device=self.device)
        for terms in self.observation_manager._group_obs_class_term_cfgs.values():
            for term_cfg in terms:
                if hasattr(term_cfg.func, "refresh"):
                    term_cfg.func.refresh()
        print(f"[wheel_legged_rl] disabled zero-weight rewards: {self.disabled_rewards}")
        print(f"[wheel_legged_rl] sim joint order: {robot.data.joint_names}")

    def desynchronize_timers(self) -> None:
        """See ``WheelLeggedEnv.desynchronize_timers``."""
        for term in self.command_manager._terms.values():
            term.time_left.uniform_(0.0, term.cfg.resampling_time_range[1])
        events = self.event_manager
        interval = events._mode_term_cfgs.get("interval", [])
        for cfg, time_left in zip(interval, events._interval_term_time_left, strict=True):
            if not cfg.is_global_time:
                time_left.uniform_(0.0, cfg.interval_range_s[1])

    def step(self, action: torch.Tensor):
        obs, rew, terminated, truncated, extras = super().step(action)
        log = dict(extras.get("log", {}))
        log.update(self._diagnostics(terminated, truncated))
        extras["log"] = log
        return obs, rew, terminated, truncated, extras

    @torch.no_grad()
    def _diagnostics(self, terminated: torch.Tensor, truncated: torch.Tensor) -> dict[str, float | torch.Tensor]:
        data = self._robot.data
        ended = int((terminated | truncated).sum())
        self._fall_rate.update(int(terminated.sum()), ended)

        torque, vel = data.applied_torque[:, self._leg_ids], data.joint_vel[:, self._leg_ids]
        power = mechanical_power_from_tensors(torque, vel)
        speed = data.root_lin_vel_b[:, :2].norm(dim=-1)
        cot, _ = cost_of_transport(power, self._mass, speed, min_speed=0.05)

        contact = contact_mask(self._contact.data.net_forces_w_history[:, :, self._foot_sensor_ids], 0.1)
        foot_vel = data.body_link_lin_vel_w[:, self._foot_body_ids, :2].norm(dim=-1)
        slip = (foot_vel * contact).sum() / contact.sum().clamp(min=1)
        # swing-height peaks: accumulate while in the air, record at touch-down (flat ground)
        height = data.body_link_pos_w[:, self._foot_body_ids, 2] - self.cfg.wl.foot_ground_offset
        self._swing_peak = torch.where(contact, self._swing_peak, torch.maximum(self._swing_peak, height))
        touchdown = contact & (self._swing_peak > 0)
        self._clearance_sum = 0.99 * self._clearance_sum + (self._swing_peak * touchdown).sum()
        self._clearance_count = 0.99 * self._clearance_count + touchdown.sum()
        self._swing_peak = torch.where(contact, torch.zeros_like(self._swing_peak), self._swing_peak)

        peak, knee = actuator_limits(self._robot)
        motor_torque, motor_vel = actuator_motor_state(self._robot)
        util = (motor_torque.abs() / peak.clamp(min=1e-9))[:, self._leg_ids]
        over = (motor_vel.abs() > knee)[:, self._leg_ids].float().mean()

        am = self.action_manager
        return {
            "Diagnostics/fall_rate": self._fall_rate.value,
            "Diagnostics/mech_power": power.mean(),
            "Diagnostics/cost_of_transport": cot,
            "Diagnostics/base_speed": speed.mean(),
            "Diagnostics/action_rate": (am.action - am.prev_action).square().sum(dim=-1).mean(),
            "Diagnostics/foot_contact_ratio": contact.float().mean(),
            "Diagnostics/foot_slip_speed": slip,
            "Diagnostics/foot_clearance": self._clearance_sum / self._clearance_count.clamp(min=1e-6),
            "Diagnostics/base_height_ratio": (
                data.root_pos_w[:, 2] / max(self.cfg.wl.nominal_base_height, 1e-6)
            ).mean(),
            "Diagnostics/torque_utilization_p95": torch.quantile(util.flatten().float(), 0.95),
            "Diagnostics/over_knee_speed_ratio": over,
        }
